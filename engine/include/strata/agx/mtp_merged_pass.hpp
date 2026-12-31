#pragma once
// include/strata/agx/mtp_merged_pass.hpp - Merged Single-Pass blk.40 MTP Verify Catch-Up +
// First Draft Step (`STRATA_MTP_MERGED_CATCHUP_DRAFT=1`, default=0).
//
// Fuses accepted-prefix MTP KV catch-up (`T_acc` rows, writing committed KV strictly for
// `[pos0 .. pos0 + T_acc - 1]`) and the first draft step (`d_1` from final accepted hidden
// state `h_{T_acc - 1}` + bonus token `t_{T_acc}`) into ONE single `blk.40` forward pass,
// while isolating chained draft steps (`d_2, d_3, ...`) in an ephemeral zero-pollution
// draft-KV scratch overlay merged via exact FlashDecoding LSE rescaling.
//
// Supports BOTH single-slot (`draft`, `draft_long`, `chain_launch`, `chain_extend`) and
// multi-slot (`WideLaunchBundle`, `2-Pool Group-Dist MTP`, `draft_slots` for WT=16 & WT=32)
// inside static CUDA Graphs, with zero draft KV pollution on reject, partial accept, or abort.

#include "strata/agx/env.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/agx/mtp_topk_agx.hpp"
#include "strata/core/mtp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace strata::agx {

/// Parse `STRATA_MTP_FAST_STAGE` env value (default=false when unset/empty/0/false/off).
inline bool parse_mtp_fast_stage_value_agx(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    if ((v[0] == '0' && v[1] == '\0') ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return false;
    }
    return true;
}

/// Opt-in MTP zero-thrash indirect front + host-mirror Q4 KV append + non-blocking SAM & compact
/// staging (`STRATA_MTP_FAST_STAGE=1`, default=0). Zero `env.hpp` edits.
inline bool mtp_fast_stage_enabled_agx() noexcept {
    static const bool on = parse_mtp_fast_stage_value_agx(std::getenv("STRATA_MTP_FAST_STAGE"));
    return on;
}

/// Per-front-row device-mapped pinned host Q4_0 K/V mirror pointers for indirect multi-slot append.
/// When non-null, writes exact Q4_0 blocks to identity host layout
/// `((pos / page_size) * kv_heads + h) * page_size + (pos % page_size)`.
struct MtpIndirectHostQ4 {
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
};
static_assert(sizeof(MtpIndirectHostQ4) == 16u, "MtpIndirectHostQ4 must be 16 bytes");

/// Per-slot Xid-31-proof eligibility guard for `kv_append_q4_indirect_host_agx_kernel`.
/// NEVER gates on process-global `qsa_kv_host_lazy()`: live serving runs `STRATA_KV_HOST_LAZY=1`
/// for main-model `kv_mode == 1`, while `layer.cpp:1652` guarantees MTP `kv_mode == 2` is ALWAYS
/// eagerly pinned with valid device-mapped `host_device_base` & `host_cpu_base`.
inline bool mtp_slot_q4_indirect_host_ok_agx(int kv_mode,
                                             const uint8_t* host_k_q4,
                                             const uint8_t* host_v_q4,
                                             const uint8_t* host_device_base,
                                             const uint8_t* host_cpu_base,
                                             bool kv_q4, bool kv_int8,
                                             bool kv_fp8, bool kv_hybrid) noexcept {
    return (kv_mode != 1) &&
           (host_k_q4 == nullptr ||
            (kv_mode == 2 && host_v_q4 != nullptr &&
             host_device_base != nullptr && host_cpu_base != nullptr)) &&
           kv_q4 && !kv_int8 && !kv_fp8 && !kv_hybrid;
}

/// Explicit GPU SAM init gate: under `fast_stage`, bare `mtp_full_chain_graph=1` MUST NOT
/// implicitly spin up `gpu_sam_pool`; explicit SAM flags are required.
inline bool mtp_gpu_sam_init_requested_agx(bool fast_stage,
                                           bool gpu_sam_trie,
                                           bool gpu_sam_arctic_shared,
                                           bool shared_swarm_on,
                                           bool mtp_sam_direct_handoff,
                                           bool mtp_full_chain_graph) noexcept {
    const bool explicit_sam =
        gpu_sam_trie || gpu_sam_arctic_shared || shared_swarm_on || mtp_sam_direct_handoff;
    if (fast_stage) return explicit_sam;
    return explicit_sam || mtp_full_chain_graph;
}

/// Pure non-blocking SAM group async launch lifecycle transition:
///   - `pending_state == 0`: idle -> returns `true` (safe to launch).
///   - `pending_state == 2`: fast-path CPU prefilter miss (no GPU event) -> clears to 0, returns `true`.
///   - `pending_state == 1`: prior async lookup event left unharvested (`NotReady`):
///       * `event_ready == 1` (`cudaSuccess`): drains `pending_state` to 0, returns `true`.
///       * `event_ready == 0` (`cudaErrorNotReady`): preserves `pending_state == 1`, returns `false` (skip).
///       * `event_ready < 0` (CUDA error): fail-closed reset `pending_state` to 0, returns `true`.
inline bool mtp_sam_try_acquire_group_slot_agx(uint8_t& pending_state, int event_ready) noexcept {
    if (pending_state == 0u) return true;
    if (pending_state == 2u) {
        pending_state = 0u;
        return true;
    }
    if (event_ready == 0) return false;
    pending_state = 0u;
    return true;
}

inline constexpr int kMtpMergedMaxSlots = 16;
inline constexpr int kMtpMergedMaxFrontT = 32;
inline constexpr int kMtpMergedMaxDraftKv = 7;
inline constexpr size_t kMtpMergedQ81BlockElems = 32u;
inline constexpr size_t kMtpMergedQ81BlockBytes = 36u;
inline constexpr size_t kMtpMergedGraphLimit = 64;
inline constexpr uintptr_t kMtpMergedIndirectMagic = static_cast<uintptr_t>(0x4D54504Du);  // "MTPM"
inline constexpr uintptr_t kMtpMergedDirectMagic = static_cast<uintptr_t>(0x4D545044u);    // "MTPD"
inline constexpr uintptr_t kMtpFullChainCondMagic = static_cast<uintptr_t>(0x4D545043u);   // "MTPC"

/// Pure Q8_1 scratch byte sizing matching `Q81Block = 36 B` (`native_q8_1_bytes(n_in, 1) * ncols`)
/// without invoking `native_q8_1_bytes`'s `ncols <= STRATA_VERIFY_MAX_T` shape guard when sizing
/// merged front scratch up to `kMtpMergedMaxFrontT` (32) on `WT=8` or `WT=16` builds.
inline size_t mtp_merged_q8_1_bytes(int n_in, int ncols) noexcept {
    if (n_in <= 0 || (n_in % static_cast<int>(kMtpMergedQ81BlockElems)) != 0 || ncols <= 0) {
        return 0u;
    }
    return static_cast<size_t>(ncols) *
           static_cast<size_t>(n_in / static_cast<int>(kMtpMergedQ81BlockElems)) *
           kMtpMergedQ81BlockBytes;
}

/// Maximum column chunk accepted by `native_quantize_q8_1` for a build with `window_max_t` (`kWindowMaxT`).
inline constexpr int mtp_merged_max_q8_cols(int window_max_t) noexcept {
    return (window_max_t >= 1) ? window_max_t : 1;
}

/// Maximum column chunk accepted by `native_mmvq` (`MAX_NCOLS = min(16, max(8, kWindowMaxT))`).
inline constexpr int mtp_merged_max_mmvq_cols(int window_max_t) noexcept {
    return (window_max_t > 16) ? 16 : ((window_max_t >= 1) ? window_max_t : 1);
}

/// Safe rest-pass slot chunk cap guaranteeing every downstream kernel (`shared_expert_multi`,
/// `d.record_rest_slots`, `native_quantize_q8_1`, `native_mmvq`, `moe_group_resident`,
/// `qsa_decode_attn_slots`) stays strictly within `[1 .. min(bm_max_t, kMtpMergedMaxSlots, kWindowMaxT, 128/k)]`
/// across WT=8, WT=16, and WT=32 builds.
inline constexpr int mtp_merged_max_rest_slots(int bm_max_t, int window_max_t, int top_k) noexcept {
    const int k_safe = (top_k >= 1) ? top_k : 1;
    const int exp_cap = 128 / k_safe;
    const int a = (bm_max_t < kMtpMergedMaxSlots) ? bm_max_t : kMtpMergedMaxSlots;
    const int b = (window_max_t < exp_cap) ? window_max_t : exp_cap;
    const int m = (a < b) ? a : b;
    return (m >= 0) ? m : 0;
}

struct MtpMergedPassState;
struct MtpMergedPassFriend;

/// Destroy sidecar merged MTP state (called from `~MtpDrafter()` and `~MtpDrafterExt()`).
void destroy_mtp_merged_state(MtpMergedPassState* p) noexcept;

/// Accessor implemented in `src/agx/core/mtp_agx.cpp` (single ODR owner of `MtpDrafterExt`).
MtpMergedPassState*& mtp_ext_merged_state_agx(ExtPtr<MtpDrafterExt>& ext);
MtpMergedPassState* mtp_ext_merged_state_peek_agx(const ExtPtr<MtpDrafterExt>& ext) noexcept;

/// True when opt-in `STRATA_MTP_MERGED_CATCHUP_DRAFT=1` is enabled (default=false).
inline bool mtp_merged_enabled_agx() noexcept {
    return env().mtp_merged_catchup_draft;
}

/// Opt-in wide batched MTP capability helpers (`STRATA_MTP_CHAIN_WIDE=1` / `STRATA_MTP_MERGED_CATCHUP_DRAFT=1` /
/// `STRATA_MTP_FULL_CHAIN_GRAPH=1`, default=0).
inline bool mtp_wide_any_enabled_agx() noexcept {
    return env().mtp_chain_wide || env().mtp_merged_catchup_draft || env().mtp_full_chain_graph;
}

inline int mtp_wide_max_drafts_agx() noexcept {
    return mtp_wide_any_enabled_agx() ? 5 : 3;
}

inline int mtp_wide_max_keep_agx() noexcept {
    return mtp_wide_any_enabled_agx() ? 6 : 4;
}

inline uint64_t mtp_wide_bm_depth_agx() noexcept {
    return mtp_wide_any_enabled_agx() ? 6ull : 4ull;
}

inline bool mtp_wide_allow_coupled_agx() noexcept {
    return mtp_wide_any_enabled_agx();
}

inline bool mtp_wide_chunk_graph_ok_agx(int chunk, int bm_max_t) noexcept {
    return env().mtp_chain_wide && chunk >= 2 && chunk <= bm_max_t;
}

/// Route multi-slot `draft_slots` into AGX sidecar when `n_items >= 2` AND either
/// `STRATA_MTP_MERGED_CATCHUP_DRAFT=1` OR `STRATA_MTP_CHAIN_WIDE=1` with any coupled slot.
/// Solo `n_items < 2` ALWAYS declines so C1 stays on zero-overhead single-slot `chain_launch`.
bool mtp_merged_or_wide_slots_needed_agx(const strata::core::MtpDrafter::BatchSlotDraft* items,
                                         int n_items) noexcept;

struct GpuSamTrieDevView;
struct GpuSamLookupBatch;

/// Live zero-host-sync CUDA 12.4+ CU_GRAPH_COND_TYPE_IF SAM -> blk.40 handoff (`STRATA_MTP_SAM_DIRECT_HANDOFF=1`).
/// Node 1 (unconditional): committed blk.40 KV catch-up (`keep` accepted rows -> zero KV desync)
///   + `gpu_sam_lookup_drafts_indirect_cond_agx_kernel` setting `cond_h = !all_matched` directly on GPU.
/// Node 2 (`CU_GRAPH_COND_TYPE_IF` body, runs ONLY when `all_matched == 0`, 0 host sync):
///   `blk.40` MoE + draft head for steps `0 .. n_out - 1` (zero-pollution ephemeral draft KV on steps `1..n_out-1`).
/// `on_ready_ingest` (optional) runs strictly AFTER full eligibility checks and conditional graph capture
/// succeed (never on `-1` fallback), preventing double-ingest when falling back to async group SAM.
/// Returns 1 if launched via conditional graph, 0 on fatal error (sets `err`), -1 if ineligible (clean fallback).
int mtp_try_launch_cond_sam_handoff_agx(strata::core::MtpDrafter& d,
                                        const GpuSamTrieDevView& sam_view,
                                        GpuSamLookupBatch* m_sam_lb,
                                        const float* src_rows,
                                        const int32_t* tokens,
                                        int64_t p, int keep, int n_out,
                                        void* wait_ev, void* done_ev,
                                        bool (*on_ready_ingest)(void* ctx, void* stream, std::string& err),
                                        void* on_ready_ctx,
                                        std::string& err) noexcept;

/// Captured multi-slot CU_GRAPH_COND_TYPE_IF full-chain MTP graph (`STRATA_MTP_FULL_CHAIN_GRAPH=1`):
/// Unconditional prefix commits blk.40 KV for all accepted rows of `n_items >= 2` slots, then
/// `mtp_full_chain_cond_gate_agx_kernel` coherently reads portable mapped `m_all_matched` via
/// `ld.global.cv.u32` and conditionally executes the multi-slot WideLaunchBundle (`d=1..n_drafts`)
/// ONLY when `all_matched == 0` (works on Home Pool 0 AND Peer Pools 1/2 with 0 host sync).
struct MtpFullChainCondGraph {
    void* exec = nullptr;
    unsigned long long cond_handle = 0ull;
    int device = -1;

    bool valid() const noexcept { return exec != nullptr && device >= 0; }
};

/// Launch captured multi-slot full-chain conditional WideLaunchBundle graph on `d.stream()`.
/// Returns 1 if launched asynchronously, 0 on fatal error (sets `err`), -1 if ineligible (clean fallback).
int mtp_try_launch_full_chain_cond_wide_agx(strata::core::MtpDrafter& d,
                                            const strata::core::MtpDrafter::BatchSlotDraft* items,
                                            int n_items, int n_drafts,
                                            const uint32_t* m_all_matched_dev,
                                            void* wait_res_ev, void* wait_sam_ev, void* done_ev,
                                            int32_t* pinned_out_drafts, float* pinned_out_probs,
                                            int* out_rank_for_item, int& out_stride,
                                            std::string& err,
                                            bool skip_can_draft_check = false) noexcept;

// =================================================================================================
// 1. Pure Host+Device Planning Contracts (WT=16 & WT=32, Static CUDA-Graph Keys, Window Math)
// =================================================================================================

struct MtpMergedSlotSpec {
    int slot_id = -1;
    int64_t pos0 = 0;         ///< first verified cell index for this slot
    int n_verified = 1;       ///< total verified window rows (accepted + rejected)
    int t_acc = 1;            ///< accepted prefix rows in [1..min(n_verified, kMtpMergedMaxFrontT)]
    int row_offset = 0;       ///< starting row inside group residual buffer `grp_R`
    int32_t tokens[32]{};     ///< verified next tokens `[0 .. n_verified - 1]`
};

/// Contiguous accepted-only flat front plan fusing catch-up `[0 .. T_acc - 2]` and final accepted
/// row `T_acc - 1` across `n_slots` into ONE front pass (0 rejected rows computed or written).
struct MtpMergedBatchPlan {
    bool valid = false;
    int n_slots = 0;
    int n_front_rows = 0;
    int n_rejected_skipped = 0;
    int slot_front_off[kMtpMergedMaxSlots]{};
    int slot_t_acc[kMtpMergedMaxSlots]{};
    int32_t acc_row_idx[kMtpMergedMaxSlots]{};
    int64_t committed_end_cell[kMtpMergedMaxSlots]{};  ///< exclusive: `pos0 + t_acc`
    int32_t row_slot[kMtpMergedMaxFrontT]{};
    int32_t row_local_k[kMtpMergedMaxFrontT]{};
    int32_t row_src_off[kMtpMergedMaxFrontT]{};
    int64_t row_cell[kMtpMergedMaxFrontT]{};
    int32_t row_token[kMtpMergedMaxFrontT]{};
};

/// Pack accepted rows `[0 .. t_acc - 1]` of each slot contiguously into one merged front batch.
/// Guarantees:
///   - ZERO rejected rows (`[t_acc .. n_verified - 1]`) are scheduled.
///   - Within each slot `i`, cells `pos0_i + 0 .. pos0_i + t_acc_i - 1` are strictly increasing
///     and distinct (zero write-write hazards in parallel KV append).
///   - `acc_row_idx[i] = slot_front_off[i] + t_acc_i - 1` points to `(h_{t_acc-1}, t_{t_acc})`.
inline MtpMergedBatchPlan pack_merged_batch_plan(const MtpMergedSlotSpec* specs, int n_slots,
                                                 int max_front_rows = kMtpMergedMaxFrontT) noexcept {
    MtpMergedBatchPlan plan{};
    if (specs == nullptr || n_slots < 1 || n_slots > kMtpMergedMaxSlots) return plan;
    const int front_lim = (std::min)(max_front_rows, kMtpMergedMaxFrontT);
    int cursor = 0;
    int skipped = 0;
    for (int i = 0; i < n_slots; ++i) {
        const MtpMergedSlotSpec& sp = specs[i];
        if (sp.pos0 < 0 || sp.n_verified < 1 || sp.t_acc < 1 || sp.t_acc > sp.n_verified || sp.t_acc > 32) {
            return MtpMergedBatchPlan{};
        }
        if (cursor + sp.t_acc > front_lim) return MtpMergedBatchPlan{};
        plan.slot_front_off[i] = cursor;
        plan.slot_t_acc[i] = sp.t_acc;
        plan.committed_end_cell[i] = sp.pos0 + sp.t_acc;
        skipped += (sp.n_verified - sp.t_acc);
        for (int k = 0; k < sp.t_acc; ++k, ++cursor) {
            plan.row_slot[cursor] = i;
            plan.row_local_k[cursor] = k;
            plan.row_src_off[cursor] = sp.row_offset + k;
            plan.row_cell[cursor] = sp.pos0 + k;
            plan.row_token[cursor] = sp.tokens[k];
        }
        plan.acc_row_idx[i] = cursor - 1;
    }
    plan.n_slots = n_slots;
    plan.n_front_rows = cursor;
    plan.n_rejected_skipped = skipped;
    plan.valid = (cursor >= n_slots);
    return plan;
}

/// Partition `n_items` sorted slots with accepted counts `keeps[0..n_items-1]` into minimal sub-chunks
/// `(offset, count)` where each sub-chunk satisfies BOTH `count <= max_rest_slots` AND
/// `sum(keeps) <= max_front_rows`. Enables full `WT=16` & `WT=32` WideLaunchBundle execution with
/// zero buffer overflow.
struct MtpMergedChunkSlice {
    int base = 0;
    int count = 0;
    int front_rows = 0;
};

/// Zero-allocation stack-friendly chunk partitioner matching `partition_merged_chunks`.
/// Returns number of slices written into `out_slices[0..max_slices-1]`, or 0 on invalid input/overflow.
inline int partition_merged_chunks_into(const int* keeps, int n_items,
                                        int max_rest_slots,
                                        MtpMergedChunkSlice* out_slices, int max_slices,
                                        int max_front_rows = kMtpMergedMaxFrontT) noexcept {
    if (keeps == nullptr || out_slices == nullptr || n_items <= 0 ||
        max_rest_slots < 1 || max_front_rows < 1 || max_slices < 1) {
        return 0;
    }
    int n_out = 0;
    int i = 0;
    while (i < n_items) {
        int cnt = 0;
        int fsum = 0;
        while (i + cnt < n_items && cnt < max_rest_slots) {
            const int k = keeps[i + cnt];
            if (k < 1 || k > max_front_rows) return 0;
            if (cnt > 0 && fsum + k > max_front_rows) break;
            fsum += k;
            ++cnt;
        }
        if (n_out >= max_slices) return 0;
        out_slices[n_out++] = {i, cnt, fsum};
        i += cnt;
    }
    return n_out;
}

inline std::vector<MtpMergedChunkSlice> partition_merged_chunks(const int* keeps, int n_items,
                                                                int max_rest_slots,
                                                                int max_front_rows = kMtpMergedMaxFrontT) {
    std::vector<MtpMergedChunkSlice> out;
    if (keeps == nullptr || n_items <= 0 || max_rest_slots < 1 || max_front_rows < 1) return out;
    int i = 0;
    while (i < n_items) {
        int cnt = 0;
        int fsum = 0;
        while (i + cnt < n_items && cnt < max_rest_slots) {
            const int k = keeps[i + cnt];
            if (k < 1 || k > max_front_rows) return {};
            if (cnt > 0 && fsum + k > max_front_rows) break;
            fsum += k;
            ++cnt;
        }
        out.push_back({i, cnt, fsum});
        i += cnt;
    }
    return out;
}

/// Exact committed-KV sliding window width for chained draft step `draft_step >= 1` when
/// committed cells are `[0 .. C - 1]` and `draft_step` ephemeral draft cells sit at `[C .. C + draft_step - 1]`.
/// When `window > 0`, `window_ids(step_c, eff_win)` selects `[max(floor, C - (window - draft_step)) .. C - 1]`
/// = `[max(floor, (C + draft_step) - window) .. C - 1]`, matching 2-pass causal window cell-for-cell.
inline int compute_committed_window_for_draft_step(int64_t window, int draft_step) noexcept {
    if (window <= 0) return 0;
    const int64_t eff = window - static_cast<int64_t>((std::max)(0, draft_step));
    const int64_t clamped = eff > 1 ? eff : 1;
    return static_cast<int>(clamped > 0x7fffffff ? 0x7fffffff : clamped);
}

/// Pointer-free static CUDA-Graph cache key for indirect multi-slot merged catch-up + draft rounds.
inline std::array<uintptr_t, 6> make_merged_indirect_graph_key(int n_front_rows, int n_slots, int n_drafts,
                                                               uint32_t kv_tag, bool has_floor,
                                                               int64_t sl_win, int64_t sl_cap) noexcept {
    const uint64_t meta = (static_cast<uint64_t>(kv_tag & 0xffffu)) |
                          (static_cast<uint64_t>(n_drafts & 0xff) << 16) |
                          (has_floor ? (1ull << 24) : 0ull);
    const uint64_t geom = (static_cast<uint64_t>(sl_win >= 0 ? sl_win : 0) & 0xffffffffull) |
                          ((static_cast<uint64_t>(sl_cap >= 0 ? sl_cap : 0) & 0xffffffffull) << 32);
    return {
        kMtpMergedIndirectMagic,
        static_cast<uintptr_t>(n_front_rows),
        static_cast<uintptr_t>(n_slots),
        static_cast<uintptr_t>(meta),
        static_cast<uintptr_t>(geom),
        static_cast<uintptr_t>(0u),
    };
}

/// Zero-heap-allocation fixed-capacity graph cache key for multi-slot merged & full-chain-cond graphs.
struct MtpBatchGraphKey {
    static constexpr int kMaxWords = 64;
    uint8_t len = 0;
    std::array<uintptr_t, kMaxWords> w{};

    void push_back(uintptr_t v) noexcept {
        if (len < kMaxWords) w[static_cast<size_t>(len++)] = v;
    }

    bool operator==(const MtpBatchGraphKey& o) const noexcept {
        if (len != o.len) return false;
        for (uint8_t i = 0; i < len; ++i) {
            if (w[static_cast<size_t>(i)] != o.w[static_cast<size_t>(i)]) return false;
        }
        return true;
    }

    bool operator!=(const MtpBatchGraphKey& o) const noexcept { return !(*this == o); }

    bool operator<(const MtpBatchGraphKey& o) const noexcept {
        if (len != o.len) return len < o.len;
        for (uint8_t i = 0; i < len; ++i) {
            if (w[static_cast<size_t>(i)] != o.w[static_cast<size_t>(i)]) {
                return w[static_cast<size_t>(i)] < o.w[static_cast<size_t>(i)];
            }
        }
        return false;
    }
};

/// Build multi-slot merged batch graph key.
/// When `front_kv_indirect == true`, drops `slot_t_acc` (and `states_acc`) so cardinality collapses
/// from `2^chunk..3^chunk` (64..729) down to `<= 7` (`d=1`) / `<= 13` (`d=2`), while strictly
/// KEEPING `slot_tagged_ptrs[0..chunk-1]` (`slot_ptr ^ cp_tag`) whenever `any_coupled == true`.
inline MtpBatchGraphKey mtp_make_batch_graph_key_agx(
    bool front_kv_indirect, bool any_coupled,
    int n_front, int chunk, int n_drafts,
    uint32_t kv_tag, bool has_floor, bool write_mapped_out,
    int64_t sl_win, int64_t sl_cap,
    const uintptr_t* state_ptrs, const int* slot_t_acc,
    const uintptr_t* slot_tagged_ptrs) noexcept {
    MtpBatchGraphKey gkey{};
    if (front_kv_indirect) {
        auto karr = make_merged_indirect_graph_key(n_front, chunk, n_drafts, kv_tag, has_floor, sl_win, sl_cap);
        if (any_coupled) {
            karr[3] = static_cast<uintptr_t>(static_cast<uint64_t>(karr[3]) | (1ull << 25));
        }
        karr[5] = static_cast<uintptr_t>(write_mapped_out ? 0u : 1u);
        for (uintptr_t v : karr) gkey.push_back(v);
        if (any_coupled && slot_tagged_ptrs != nullptr) {
            for (int i = 0; i < chunk; ++i) gkey.push_back(slot_tagged_ptrs[i]);
        }
        return gkey;
    }
    gkey.push_back(kMtpMergedDirectMagic);
    gkey.push_back(static_cast<uintptr_t>(n_front));
    gkey.push_back(static_cast<uintptr_t>(chunk));
    gkey.push_back(static_cast<uintptr_t>(
        (static_cast<uint64_t>(kv_tag) << 16) |
        (static_cast<uint64_t>(n_drafts) << 4) |
        (has_floor ? 1ull : 0ull) |
        (any_coupled ? 2ull : 0ull) |
        (write_mapped_out ? 0ull : 4ull)));
    gkey.push_back(static_cast<uintptr_t>(sl_win));
    gkey.push_back(static_cast<uintptr_t>(sl_cap));
    for (int i = 0; i < chunk; ++i) {
        gkey.push_back(state_ptrs ? state_ptrs[i] : 0u);
        gkey.push_back(slot_t_acc ? static_cast<uintptr_t>(slot_t_acc[i]) : 0u);
        if (any_coupled && slot_tagged_ptrs != nullptr) {
            gkey.push_back(slot_tagged_ptrs[i]);
        }
    }
    return gkey;
}

/// Build multi-slot full-chain conditional graph key with the same `front_kv_indirect` collapse
/// and strict `any_coupled` `slot_tagged_ptrs[0..chunk-1]` anti-aliasing invariant.
inline MtpBatchGraphKey mtp_make_full_chain_cond_graph_key_agx(
    bool front_kv_indirect, bool any_coupled,
    int n_front, int chunk, int n_drafts,
    uint32_t kv_tag, int tier_tag, bool has_floor,
    int64_t sl_win, int64_t sl_cap, uintptr_t m_all_matched_dev,
    const uintptr_t* state_ptrs, const int* slot_t_acc,
    const uintptr_t* slot_tagged_ptrs) noexcept {
    MtpBatchGraphKey gkey{};
    gkey.push_back(kMtpFullChainCondMagic);
    gkey.push_back(static_cast<uintptr_t>(n_front));
    gkey.push_back(static_cast<uintptr_t>(chunk));
    gkey.push_back(static_cast<uintptr_t>(
        (static_cast<uint64_t>(kv_tag & 0xffffu) << 16) |
        (static_cast<uint64_t>(n_drafts & 0xff) << 8) |
        (static_cast<uint64_t>(tier_tag & 0xf) << 4) |
        (has_floor ? 1ull : 0ull) |
        (any_coupled ? 2ull : 0ull) |
        (front_kv_indirect ? 4ull : 0ull)));
    gkey.push_back(static_cast<uintptr_t>(sl_win));
    gkey.push_back(static_cast<uintptr_t>(sl_cap));
    gkey.push_back(m_all_matched_dev);
    if (!front_kv_indirect) {
        for (int i = 0; i < chunk; ++i) {
            gkey.push_back(state_ptrs ? state_ptrs[i] : 0u);
            gkey.push_back(slot_t_acc ? static_cast<uintptr_t>(slot_t_acc[i]) : 0u);
            if (any_coupled && slot_tagged_ptrs != nullptr) {
                gkey.push_back(slot_tagged_ptrs[i]);
            }
        }
    } else if (any_coupled && slot_tagged_ptrs != nullptr) {
        for (int i = 0; i < chunk; ++i) {
            gkey.push_back(slot_tagged_ptrs[i]);
        }
    }
    return gkey;
}

/// Compact batch staging byte-layout descriptor matching `MtpMergedPassState::carve_batch_stage`.
/// Packs `DraftStepMeta[0..D-1]` contiguously after the front/acc prefix and places legacy `f_pos`
/// at the tail so `STRATA_MTP_FAST_STAGE=1` uploads only `[0 .. active_bytes(n_drafts))` in 1 H2D.
struct MtpBatchStageLayout {
    uint64_t prefix_bytes = 0;
    uint64_t step_bytes = 0;
    uint64_t total_bytes = 0;

    uint64_t active_bytes(int n_drafts, bool fast_stage, bool native_rope, int max_steps = 8) const noexcept {
        if (!fast_stage || !native_rope) return total_bytes;
        const int lim = (max_steps >= 1) ? max_steps : 1;
        const int nd = (n_drafts < 1) ? 1 : ((n_drafts > lim) ? lim : n_drafts);
        const uint64_t act = prefix_bytes + static_cast<uint64_t>(nd) * step_bytes;
        return (act < total_bytes) ? act : total_bytes;
    }
};

inline MtpBatchStageLayout mtp_compute_batch_stage_layout_agx(
    uint64_t F, uint64_t S, uint64_t NH, uint64_t NKV, uint64_t D,
    uint64_t qsa_pool_bytes = sizeof(strata::kernels::QsaAttnPools)) noexcept {
    auto a16 = [](uint64_t n) noexcept -> uint64_t { return (n + 15ull) & ~15ull; };
    uint64_t used = 0ull;
    used += a16(F * sizeof(int32_t));
    used += a16(F * 4u * sizeof(int32_t));
    used += a16(F * NKV * sizeof(int32_t));
    used += a16(F * sizeof(const float*));
    used += a16(F * qsa_pool_bytes);
    used += a16(F * sizeof(MtpIndirectHostQ4));
    used += a16(S * sizeof(int32_t));
    used += a16(S * sizeof(int32_t));
    used += a16(S * qsa_pool_bytes);
    const uint64_t prefix = used;
    const uint64_t step = a16(S * 4u * sizeof(int32_t)) +
                          a16(S * 4u * sizeof(int32_t)) +
                          a16(S * NH * sizeof(int32_t)) +
                          a16(S * NKV * sizeof(int32_t));
    used += D * step;
    used += a16(F * NH * sizeof(int32_t));
    const uint64_t total = (used + 255ull) & ~255ull;
    return {prefix, step, total};
}

/// First-principles launch & front-weight-read accounting comparing upstream 2-pass / multi-pass
/// `draft_slots` (and untrimmed `chain_launch`) against the AGX merged single-pass path.
struct MtpMergedRooflineMetrics {
    int baseline_front_passes = 1;       ///< upstream: `max_keep` passes (1..4) in multi-slot; 2 in draft_long
    int merged_front_passes = 1;         ///< merged single-pass: ALWAYS 1 single front pass for `[0 .. T_acc - 1]`
    int baseline_mid_syncs = 0;          ///< upstream multi_mode: `max(0, max_keep - 2)` host stream syncs.
    int merged_mid_syncs = 0;            ///< merged single-pass: 0 host stream syncs (1 static CUDA Graph)
    int baseline_front_weight_reads = 1; ///< number of times dense front weights are streamed from DRAM
    int merged_front_weight_reads = 1;
    int baseline_draft_kv_writes = 0;    ///< speculative draft cells written into committed `QsaState`
    int merged_draft_kv_writes = 0;      ///< merged single-pass: ALWAYS 0.
};

inline MtpMergedRooflineMetrics compute_merged_roofline(int max_keep, int n_drafts,
                                                        bool is_batch_slots) noexcept {
    MtpMergedRooflineMetrics m{};
    const int mk = (std::max)(1, max_keep);
    const int nd = (std::max)(1, n_drafts);
    if (is_batch_slots) {
        m.baseline_front_passes = mk;
        m.baseline_front_weight_reads = mk;
        m.baseline_mid_syncs = (mk > 2) ? (mk - 2) : 0;
    } else {
        m.baseline_front_passes = (mk > 8) ? 2 : 1;
        m.baseline_front_weight_reads = m.baseline_front_passes;
        m.baseline_mid_syncs = 0;
    }
    m.merged_front_passes = 1;
    m.merged_front_weight_reads = 1;
    m.merged_mid_syncs = 0;
    m.baseline_draft_kv_writes = (nd > 1) ? (nd - 1) : 0;
    m.merged_draft_kv_writes = 0;
    return m;
}

// =================================================================================================
// 2. CUDA Sidecar Kernel Dispatch Declarations (implemented in src/agx/cuda/mtp_merged_pass_agx.cu)
// =================================================================================================

namespace cuda {

/// Compact `n_slots` final-accepted rows (`acc_idx[0..n_slots-1]`) from flat merged front buffers
/// into contiguous `[0..n_slots-1]` rest buffers in 1 CUDA-graph-capturable launch (0 B ptxas reg-spills).
void mtp_compact_accepted_rows_agx(const int32_t* acc_idx_d, int n_slots,
                                   const float* R_src, const float* inj_src,
                                   const float* mixed_src, const uint8_t* xq_src,
                                   float* R_dst, float* inj_dst,
                                   float* mixed_dst, uint8_t* xq_dst,
                                   int hcn, int hc, int n_embd, int q8_row_bytes,
                                   void* stream) noexcept;

/// Store ephemeral `(kcur, vcur)` of chained draft step `draft_step` (`0 .. max_draft_kv - 1`)
/// into private per-slot FP32 scratch (ZERO writes to committed `QsaState st_`, 0 B ptxas reg-spills).
void mtp_draft_kv_store_agx(const float* kcur, const float* vcur,
                            float* draft_k, float* draft_v,
                            int n_slots, int draft_step, int max_draft_kv,
                            int kv_row_floats, void* stream) noexcept;

/// Exact FlashDecoding LSE merge of `n_draft_kv` (`1..7`) ephemeral draft KV cells into
/// committed attention output `attn` using `(part_m, part_l)` already written in `scratch`
/// by `qsa_decode_attn_*` (0 B ptxas reg-spills, CUDA-Graph capturable).
void mtp_draft_kv_lse_merge_agx(const float* q, const float* draft_k, const float* draft_v,
                                const float* scratch, const int32_t* steps_c, float* attn,
                                int n_q, int n_head, int n_kv_heads, int head_dim,
                                int n_chunks, long long scratch_stride,
                                int n_draft_kv, int max_draft_kv, int slot_offset,
                                void* stream) noexcept;

/// Single-launch indirect Q4_0 KV append across `n_tokens` front rows with optional device-mapped
/// host-mirror writes (`host_d[step_idx]`, identity logical layout
/// `((pos / page_size) * kv_heads + h) * page_size + (pos % page_size)`).
/// Bit-identical (`0.0-ULP`, `memcmp == 0`) to per-slot `kv_append_q4_steps` + `kv_append_q4_indirect`.
void kv_append_q4_indirect_host_agx(const strata::kernels::QsaAttnPools* pools_d,
                                    const MtpIndirectHostQ4* host_d,
                                    const int32_t* steps, int step_stride,
                                    const float* kcur, const float* vcur,
                                    int cur_stride, int n_tokens,
                                    const strata::kernels::QsaShapes& s,
                                    void* stream) noexcept;

}  // namespace cuda

// =================================================================================================
// 3. Runtime Sidecar Hooks (implemented in src/agx/core/mtp_merged_pass_agx.cpp)
//    Return convention for `mtp_try_*`:  1 = handled & succeeded, 0 = handled & failed (`err` set),
//                                       -1 = declined (fall through cleanly to upstream path).
// =================================================================================================

void mtp_merged_on_destroy_agx(strata::core::MtpDrafter& d) noexcept;

int mtp_try_draft_single_merged_agx(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                                    int64_t p, int a, int32_t* drafts, std::string& err,
                                    float* probs, float min_p, int* n_drafts,
                                    strata::core::MtpDrafter::DraftResult* result);

int mtp_try_draft_long_merged_agx(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                                  int64_t p, int a, int32_t* drafts, std::string& err,
                                  float* probs, float min_p, int* n_drafts,
                                  strata::core::MtpDrafter::DraftResult* result);

bool mtp_prepare_chain_merged_agx(strata::core::MtpDrafter& d, std::string& err);

int mtp_try_chain_launch_merged_agx(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                                    int64_t p, int a, const int32_t* force, int n_force,
                                    int n_out, int n_early, std::string& err);

int mtp_try_chain_extend_merged_agx(strata::core::MtpDrafter& d, int n_out, std::string& err);

int mtp_try_draft_slots_merged_agx(strata::core::MtpDrafter& d,
                                   const strata::core::MtpDrafter::BatchSlotDraft* items,
                                   int n_items, std::string& err, int n_drafts);

/// Pure classifier for fatal OOM / hardware / Xid / SharedKvPool faults that MUST NEVER be masked as fallback.
inline bool is_mtp_fatal_hw_or_oom_error_agx(const std::string& err) noexcept {
    if (err.empty()) return false;
    const auto has = [&](const char* needle) noexcept {
        return err.find(needle) != std::string::npos;
    };
    return has("out of memory") || has("OOM") || has("does not fit") || has("shared_kv_pool") ||
           has("illegal memory access") || has("illegal instruction") ||
           has("unspecified launch failure") || has("misaligned address") ||
           has("ECC") || has("hardware") || has("device-side assert") || has("Xid");
}

/// Pure classifier for MTP graph-capture errors eligible for fail-closed fallback (covers all CUDA 900-908
/// stream-capture error strings while strictly denying OOM/Xid/hardware/SharedKvPool faults).
inline bool is_mtp_capture_fallback_error_agx(const std::string& err) noexcept {
    if (err.empty() || is_mtp_fatal_hw_or_oom_error_agx(err)) return false;
    const auto has = [&](const char* needle) noexcept {
        return err.find(needle) != std::string::npos;
    };
    return has("when stream is capturing") ||
           has("during capture") ||
           has("capture sequence") ||
           has("capture was not ended") ||
           has("capturing stream") ||
           has("uncaptured work") ||
           has("capturing blocking stream") ||
           has("implicit stream") ||
           has("stream capture") ||
           has("StreamCapture") ||
           has("capture failed") ||
           has("BeginCaptureToGraph") ||
           has("begin batch graph capture") ||
           has("begin single round capture") ||
           has("begin single step capture") ||
           has("already capturing") ||
           has("captured stream") ||
           has("unjoined") ||
           has("shared expert fork") ||
           has("shared expert join");
}

/// Non-blocking async packed WideLaunchBundle dispatch (ZERO `cudaStreamSynchronize` at launch).
/// Launches ONE captured static merged CUDA Graph on `d.stream()` after `wait_ev`, enqueues async
/// D2H of `[n_drafts, out_stride]` into caller's per-group pinned buffers, and records `done_ev`.
/// Returns 1 = async launched cleanly (`out_rank_for_item[i]` maps input item `i` to column index in
/// `pinned_out_drafts[ds * out_stride + col]`), 0 = fatal error (`err` set), -1 = declined (sync/PoolWorker
/// fallback for multi-slice >32 front rows), -2 = capture failed closed (immediate clean per-slot fallback).
int mtp_launch_wide_slots_async_agx(strata::core::MtpDrafter& d,
                                    const strata::core::MtpDrafter::BatchSlotDraft* items,
                                    int n_items, int n_drafts,
                                    void* wait_ev, void* done_ev,
                                    int32_t* pinned_out_drafts, float* pinned_out_probs,
                                    int* out_rank_for_item, int& out_stride,
                                    std::string& err,
                                    bool skip_can_draft_check = false);

// =================================================================================================
// 4. Deterministic Offline CPU Reference Engine (Parity, Causal Mask & Zero-Pollution Verifier)
// =================================================================================================

namespace mtp_merged_ref {

struct CpuMtpModel {
    int n_head = 4;
    int n_kv_head = 2;
    int head_dim = 16;
    int vocab_size = 32;
    int page_size = 4;
    // Synthetic deterministic linear projections:
    //   input vector x(cell) = hidden[cell] + embed[token] in R^D (D = n_head * head_dim)
    std::vector<float> embed_table;  // [vocab_size, D]
    std::vector<float> w_q;          // [D, D]
    std::vector<float> w_k;          // [KV_D, D]
    std::vector<float> w_v;          // [KV_D, D]
    std::vector<float> w_o;          // [D, D]
    std::vector<float> w_head;       // [vocab_size, D]

    int dim() const noexcept { return n_head * head_dim; }
    int kv_dim() const noexcept { return n_kv_head * head_dim; }
};

struct CpuMtpKvSlot {
    int max_cells = 0;
    int kv_dim = 0;
    int page_size = 4;
    std::vector<float> k_pool;       // [max_cells, kv_dim]
    std::vector<float> v_pool;       // [max_cells, kv_dim]
    std::vector<uint8_t> written;    // [max_cells]
    int committed_high_water = -1;   ///< highest cell index ever written into committed pool
    int max_page_prepared = -1;      ///< highest page index touched by SharedKvPool prepare
    int kv_write_ops = 0;
    int front_pass_launches = 0;

    void init(int max_c, int kvd, int ps = 4) {
        max_cells = max_c;
        kv_dim = kvd;
        page_size = ps;
        k_pool.assign(static_cast<size_t>(max_c) * static_cast<size_t>(kvd), 0.0f);
        v_pool.assign(static_cast<size_t>(max_c) * static_cast<size_t>(kvd), 0.0f);
        written.assign(static_cast<size_t>(max_c), 0u);
        committed_high_water = -1;
        max_page_prepared = -1;
        kv_write_ops = 0;
        front_pass_launches = 0;
    }

    void prepare_pages(int cell0, int count) {
        if (count <= 0) return;
        const int last_page = (cell0 + count - 1) / page_size;
        if (last_page > max_page_prepared) max_page_prepared = last_page;
    }

    void write_cell(int cell, const float* k, const float* v) {
        if (cell < 0 || cell >= max_cells) return;
        std::memcpy(k_pool.data() + static_cast<size_t>(cell) * kv_dim, k, static_cast<size_t>(kv_dim) * sizeof(float));
        std::memcpy(v_pool.data() + static_cast<size_t>(cell) * kv_dim, v, static_cast<size_t>(kv_dim) * sizeof(float));
        written[static_cast<size_t>(cell)] = 1u;
        if (cell > committed_high_water) committed_high_water = cell;
        ++kv_write_ops;
    }
};

inline void cpu_rope_apply(float* vec, int n_heads, int head_dim, int pos) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* row = vec + static_cast<size_t>(h) * head_dim;
        for (int i = 0; i < half; ++i) {
            const double theta = static_cast<double>(pos) / std::pow(10000.0, (2.0 * i) / static_cast<double>(head_dim));
            const float c = static_cast<float>(std::cos(theta));
            const float s = static_cast<float>(std::sin(theta));
            const float x0 = row[i];
            const float x1 = row[i + half];
            row[i] = x0 * c - x1 * s;
            row[i + half] = x0 * s + x1 * c;
        }
    }
}

inline void cpu_matvec(const std::vector<float>& W, const float* x, float* y, int n_out, int n_in) {
    for (int o = 0; o < n_out; ++o) {
        double acc = 0.0;
        const float* row = W.data() + static_cast<size_t>(o) * n_in;
        for (int k = 0; k < n_in; ++k) acc += static_cast<double>(row[k]) * static_cast<double>(x[k]);
        y[o] = static_cast<float>(acc);
    }
}

inline void cpu_mtp_front_row(const CpuMtpModel& m, const float* hidden, int32_t token, int pos,
                              std::vector<float>& mixed_out, std::vector<float>& k_out,
                              std::vector<float>& v_out) {
    const int D = m.dim();
    const int KVD = m.kv_dim();
    mixed_out.resize(static_cast<size_t>(D));
    const float* emb = m.embed_table.data() + static_cast<size_t>(token % m.vocab_size) * D;
    for (int d = 0; d < D; ++d) mixed_out[static_cast<size_t>(d)] = hidden[d] + emb[d];
    k_out.resize(static_cast<size_t>(KVD));
    v_out.resize(static_cast<size_t>(KVD));
    cpu_matvec(m.w_k, mixed_out.data(), k_out.data(), KVD, D);
    cpu_matvec(m.w_v, mixed_out.data(), v_out.data(), KVD, D);
    cpu_rope_apply(k_out.data(), m.n_kv_head, m.head_dim, pos);
}

struct CpuAttnPartials {
    std::vector<float> attn;    // [n_head * head_dim]
    std::vector<float> m_head;  // [n_head]
    std::vector<float> l_head;  // [n_head]
};

inline CpuAttnPartials cpu_attend_committed(const CpuMtpModel& m, const CpuMtpKvSlot& kv,
                                            const float* q, int n_kv_committed, int window, int floor_cell) {
    CpuAttnPartials out{};
    const int NH = m.n_head, NKV = m.n_kv_head, HD = m.head_dim;
    const int G = NH / NKV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    out.attn.assign(static_cast<size_t>(NH * HD), 0.0f);
    out.m_head.assign(static_cast<size_t>(NH), -std::numeric_limits<float>::max());
    out.l_head.assign(static_cast<size_t>(NH), 0.0f);

    int start = 0;
    if (window > 0 && n_kv_committed > window) start = n_kv_committed - window;
    if (floor_cell > start) start = floor_cell;
    if (start > n_kv_committed) start = n_kv_committed;

    for (int h = 0; h < NH; ++h) {
        const int kvh = h / G;
        const float* qh = q + static_cast<size_t>(h) * HD;
        float M = -std::numeric_limits<float>::max();
        std::vector<float> scores;
        scores.reserve(static_cast<size_t>(n_kv_committed - start));
        for (int c = start; c < n_kv_committed; ++c) {
            const float* kh = kv.k_pool.data() + static_cast<size_t>(c) * kv.kv_dim + static_cast<size_t>(kvh) * HD;
            double dot = 0.0;
            for (int d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
            const float s = static_cast<float>(dot) * scale;
            scores.push_back(s);
            if (s > M) M = s;
        }
        float L = 0.0f;
        for (int idx = 0; idx < n_kv_committed - start; ++idx) {
            const int c = start + idx;
            const float w = std::exp(scores[static_cast<size_t>(idx)] - M);
            L += w;
            const float* vh = kv.v_pool.data() + static_cast<size_t>(c) * kv.kv_dim + static_cast<size_t>(kvh) * HD;
            for (int d = 0; d < HD; ++d) out.attn[static_cast<size_t>(h * HD + d)] += w * vh[d];
        }
        if (L > 0.0f) {
            for (int d = 0; d < HD; ++d) out.attn[static_cast<size_t>(h * HD + d)] /= L;
        }
        out.m_head[static_cast<size_t>(h)] = M;
        out.l_head[static_cast<size_t>(h)] = L;
    }
    return out;
}

inline void cpu_lse_merge_draft_kv(const CpuMtpModel& m, const float* q,
                                   const std::vector<std::vector<float>>& draft_k,
                                   const std::vector<std::vector<float>>& draft_v,
                                   int n_draft_kv, CpuAttnPartials& state) {
    if (n_draft_kv <= 0) return;
    const int NH = m.n_head, NKV = m.n_kv_head, HD = m.head_dim;
    const int G = NH / NKV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / G;
        const float* qh = q + static_cast<size_t>(h) * HD;
        const float M_c = state.m_head[static_cast<size_t>(h)];
        const float L_c = state.l_head[static_cast<size_t>(h)];
        float M_all = M_c;
        std::vector<float> ds(static_cast<size_t>(n_draft_kv), 0.0f);
        for (int k = 0; k < n_draft_kv; ++k) {
            const float* kh = draft_k[static_cast<size_t>(k)].data() + static_cast<size_t>(kvh) * HD;
            double dot = 0.0;
            for (int d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
            ds[static_cast<size_t>(k)] = static_cast<float>(dot) * scale;
            if (ds[static_cast<size_t>(k)] > M_all) M_all = ds[static_cast<size_t>(k)];
        }
        const float w_c = (L_c > 0.0f && M_c > -std::numeric_limits<float>::max() * 0.5f)
                              ? (L_c * std::exp(M_c - M_all))
                              : 0.0f;
        float L_all = w_c;
        std::vector<float> acc(static_cast<size_t>(HD), 0.0f);
        for (int d = 0; d < HD; ++d) acc[static_cast<size_t>(d)] = w_c * state.attn[static_cast<size_t>(h * HD + d)];
        for (int k = 0; k < n_draft_kv; ++k) {
            const float p = std::exp(ds[static_cast<size_t>(k)] - M_all);
            L_all += p;
            const float* vh = draft_v[static_cast<size_t>(k)].data() + static_cast<size_t>(kvh) * HD;
            for (int d = 0; d < HD; ++d) acc[static_cast<size_t>(d)] += p * vh[d];
        }
        for (int d = 0; d < HD; ++d) {
            state.attn[static_cast<size_t>(h * HD + d)] = (L_all > 0.0f) ? (acc[static_cast<size_t>(d)] / L_all) : 0.0f;
        }
        state.m_head[static_cast<size_t>(h)] = M_all;
        state.l_head[static_cast<size_t>(h)] = L_all;
    }
}

struct CpuDraftRoundOutput {
    std::vector<int32_t> drafts;               // [n_drafts]
    std::vector<std::vector<float>> logits;    // [n_drafts][vocab_size]
    std::vector<std::vector<float>> attn_out;  // [n_drafts][D]
};

inline int32_t cpu_argmax(const std::vector<float>& logits) {
    int32_t best = 0;
    for (int32_t i = 1; i < static_cast<int32_t>(logits.size()); ++i) {
        if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
    }
    return best;
}

/// Reference 2-pass baseline:
///   Pass 1: catch-up rows `[0 .. t_acc - 2]` (1 launch per catch-up step or separate pass)
///   Pass 2: draft-1 row `t_acc - 1` (`front` + `rest`)
///   Steps `d = 1 .. n_drafts - 1`: writes speculative draft K/V directly into `kv` (POLLUTING `kv`!)
///   Optional `pollute_rejected`: models upstream `chain_launch` writing rejected rows `[t_acc .. n_ver - 1]`.
inline CpuDraftRoundOutput run_two_pass_baseline(const CpuMtpModel& m, CpuMtpKvSlot& kv,
                                                 const float* R_rows, const int32_t* tokens,
                                                 int pos0, int n_verified, int t_acc, int n_drafts,
                                                 int window = 0, int floor_cell = 0,
                                                 bool pollute_rejected = false) {
    const int D = m.dim();
    CpuDraftRoundOutput out{};
    out.drafts.resize(static_cast<size_t>(n_drafts), 0);
    out.logits.resize(static_cast<size_t>(n_drafts));
    out.attn_out.resize(static_cast<size_t>(n_drafts));

    kv.prepare_pages(pos0, (std::max)(pollute_rejected ? n_verified : t_acc, t_acc + n_drafts - 1));
    std::vector<float> mixed, k_vec, v_vec;
    // Pass 1: separate catch-up over [0 .. t_acc - 2]
    if (t_acc > 1) {
        ++kv.front_pass_launches;
        for (int k = 0; k < t_acc - 1; ++k) {
            cpu_mtp_front_row(m, R_rows + static_cast<size_t>(k) * D, tokens[k], pos0 + k, mixed, k_vec, v_vec);
            kv.write_cell(pos0 + k, k_vec.data(), v_vec.data());
        }
    }
    if (pollute_rejected && n_verified > t_acc) {
        for (int k = t_acc; k < n_verified; ++k) {
            cpu_mtp_front_row(m, R_rows + static_cast<size_t>(k) * D, tokens[k], pos0 + k, mixed, k_vec, v_vec);
            kv.write_cell(pos0 + k, k_vec.data(), v_vec.data());
        }
    }
    // Pass 2: separate draft-1 front + rest on row a = t_acc - 1
    ++kv.front_pass_launches;
    const int a = t_acc - 1;
    std::vector<float> cur_hidden(R_rows + static_cast<size_t>(a) * D, R_rows + static_cast<size_t>(a + 1) * D);
    int32_t cur_tok = tokens[a];
    for (int d = 0; d < n_drafts; ++d) {
        const int cell = pos0 + a + d;
        cpu_mtp_front_row(m, cur_hidden.data(), cur_tok, cell, mixed, k_vec, v_vec);
        kv.write_cell(cell, k_vec.data(), v_vec.data());  // d >= 1 pollutes committed KV.
        std::vector<float> q(static_cast<size_t>(D));
        cpu_matvec(m.w_q, mixed.data(), q.data(), D, D);
        cpu_rope_apply(q.data(), m.n_head, m.head_dim, cell);
        auto ap = cpu_attend_committed(m, kv, q.data(), cell + 1, window, floor_cell);
        out.attn_out[static_cast<size_t>(d)] = ap.attn;
        std::vector<float> bo(static_cast<size_t>(D));
        cpu_matvec(m.w_o, ap.attn.data(), bo.data(), D, D);
        for (int i = 0; i < D; ++i) cur_hidden[static_cast<size_t>(i)] = mixed[static_cast<size_t>(i)] + bo[static_cast<size_t>(i)];
        out.logits[static_cast<size_t>(d)].resize(static_cast<size_t>(m.vocab_size));
        cpu_matvec(m.w_head, cur_hidden.data(), out.logits[static_cast<size_t>(d)].data(), m.vocab_size, D);
        cur_tok = cpu_argmax(out.logits[static_cast<size_t>(d)]);
        out.drafts[static_cast<size_t>(d)] = cur_tok;
    }
    return out;
}

/// Merged Single-Pass reference:
///   ONE front pass over `[0 .. t_acc - 1]` (writes committed KV strictly for `[pos0 .. pos0 + t_acc - 1]`),
///   compacts ONLY row `a = t_acc - 1`, runs draft-1 rest, and runs chained steps `d = 1 .. n_drafts - 1`
///   using ephemeral draft-KV scratch + exact FlashDecoding LSE merge (ZERO writes to `kv` past `pos0 + t_acc - 1`!).
inline CpuDraftRoundOutput run_merged_single_pass(const CpuMtpModel& m, CpuMtpKvSlot& kv,
                                                  const float* R_rows, const int32_t* tokens,
                                                  int pos0, int n_verified, int t_acc, int n_drafts,
                                                  int window = 0, int floor_cell = 0) {
    (void) n_verified;
    const int D = m.dim();
    CpuDraftRoundOutput out{};
    out.drafts.resize(static_cast<size_t>(n_drafts), 0);
    out.logits.resize(static_cast<size_t>(n_drafts));
    out.attn_out.resize(static_cast<size_t>(n_drafts));

    // Strictly committed prefix pages only — NEVER allocates shared KV pages for draft steps.
    kv.prepare_pages(pos0, t_acc);
    ++kv.front_pass_launches;

    std::vector<std::vector<float>> front_mixed(static_cast<size_t>(t_acc));
    std::vector<float> k_vec, v_vec;
    for (int k = 0; k < t_acc; ++k) {
        cpu_mtp_front_row(m, R_rows + static_cast<size_t>(k) * D, tokens[k], pos0 + k,
                          front_mixed[static_cast<size_t>(k)], k_vec, v_vec);
        kv.write_cell(pos0 + k, k_vec.data(), v_vec.data());
    }

    const int a = t_acc - 1;
    const int n_kv_committed = pos0 + t_acc;
    // Draft 0 (first draft step d_1) from compacted row a = t_acc - 1
    std::vector<float> cur_mixed = front_mixed[static_cast<size_t>(a)];
    std::vector<float> cur_hidden(static_cast<size_t>(D), 0.0f);
    std::vector<std::vector<float>> ephem_k, ephem_v;

    for (int d = 0; d < n_drafts; ++d) {
        const int cell = pos0 + a + d;
        if (d > 0) {
            std::vector<float> dk, dv;
            cpu_mtp_front_row(m, cur_hidden.data(), out.drafts[static_cast<size_t>(d - 1)], cell,
                              cur_mixed, dk, dv);
            // Ephemeral scratch ONLY — ZERO committed KV writes.
            ephem_k.push_back(std::move(dk));
            ephem_v.push_back(std::move(dv));
        }
        std::vector<float> q(static_cast<size_t>(D));
        cpu_matvec(m.w_q, cur_mixed.data(), q.data(), D, D);
        cpu_rope_apply(q.data(), m.n_head, m.head_dim, cell);

        const int eff_win = compute_committed_window_for_draft_step(window, d);
        auto ap = cpu_attend_committed(m, kv, q.data(), n_kv_committed, eff_win, floor_cell);
        if (d > 0) {
            cpu_lse_merge_draft_kv(m, q.data(), ephem_k, ephem_v, d, ap);
        }
        out.attn_out[static_cast<size_t>(d)] = ap.attn;
        std::vector<float> bo(static_cast<size_t>(D));
        cpu_matvec(m.w_o, ap.attn.data(), bo.data(), D, D);
        for (int i = 0; i < D; ++i) cur_hidden[static_cast<size_t>(i)] = cur_mixed[static_cast<size_t>(i)] + bo[static_cast<size_t>(i)];
        out.logits[static_cast<size_t>(d)].resize(static_cast<size_t>(m.vocab_size));
        cpu_matvec(m.w_head, cur_hidden.data(), out.logits[static_cast<size_t>(d)].data(), m.vocab_size, D);
        out.drafts[static_cast<size_t>(d)] = cpu_argmax(out.logits[static_cast<size_t>(d)]);
    }
    return out;
}

}  // namespace mtp_merged_ref

}  // namespace strata::agx
