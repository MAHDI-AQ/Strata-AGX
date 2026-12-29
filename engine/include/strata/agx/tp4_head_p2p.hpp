#pragma once
// include/strata/agx/tp4_head_p2p.hpp - Vocab-Sharded TP2/TP3/TP4 (248,320-vocab) LM-Head
// BAR1-P2P Transport & Exact 0.0-ULP Register-Only Batcher Bitonic Merge Primitive.
//
// Self-contained AGX sidecar transport contract for sharded LM-head dispatch:
//   - Supports n_shards in {2, 3, 4} with arbitrary asymmetric vocab_offset / vocab_rows per shard
//     (e.g., 2-GPU TP2 {124160, 124160} or asymmetric 3-GPU TP3 {96000, 96000, 56320}).
//   - Two sync modes:
//       * Tp4SyncMode::kGraphEvents (default): narrow `ev_bcast_ready` recorded under
//         `OnDevice(recorder_gpu)` so peer shards launch FIRST while master launches concurrently.
//       * Tp4SyncMode::kBar1LocalSem: device-resident monotonic `uint32_t* d_epoch` bumped IN-GRAPH
//         (NEVER frozen host scalar `uint32_t gen`!) + relaxed-poll-single-acquire `bar1_p2p_sem`.
//   - Two gather packet modes:
//       * Tp4HeadGatherMode::kTopk64_576B: 512 B int2 Top-64 + 64 B nf[16] = 576 B/row.
//       * Tp4HeadGatherMode::kFlashSample_16B: 16 B/row {max_val, global_id, nf_flag, _pad}
//         transferred in ONE 128-bit `st.global.cs.v4.u32` store per row.
//   - Optional 2-hop relay (`relay_shard_idx >= 0` for T >= 16) to cut master x4 uplink pressure.
//   - Fail-closed host-bounce fallback (`!p2p_direct`): WC payloads + coherent non-WC 64B-padded
//     flags + mandatory one-shot VRAM pull (never direct multi-CTA WC reads, never `ld.global.nc`
//     on peer-written RX buffers!).
//   - 0.0-ULP register-only Batcher warp bitonic 4->2->1 merge (18 warp shuffles, < 0.2 us) with
//     canonical -0.0f -> +0.0f, exact `(av > bv) || (av == bv && ai < bi)` tie-breaking, `nf`
//     OR-reduce across all shards, and zero-NaN `all_masked_out` handling.

#include "strata/agx/bar1_p2p_sem.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::agx {

#define STRATA_TP4_HEAD_EPILOGUE_BCAST_ABI 1

inline constexpr int kTp4MaxShards       = 4;
inline constexpr int kTp4TopkK           = 64;
inline constexpr int kTp4NfWordsPerRow   = 16;   // 64 B / row
inline constexpr int kTp4MaxT            = 64;

enum class Tp4SyncMode : uint8_t {
    kGraphEvents  = 0,  ///< Default: narrow CUDA event fork/join (events created on recorder GPU!)
    kBar1LocalSem = 1,  ///< Device-resident in-graph monotonic epoch + relaxed-poll local VRAM sem
    kLlUint2Flash = 2,  ///< Zero-fence LL uint2 {data_u32, seq_u32} flag-in-data strictly for 16B FlashSampling gather
};

enum class Tp4HeadGatherMode : uint8_t {
    kTopk64_576B     = 0,  ///< 512 B int2[64] Top-64 + 64 B uint32_t[16] nf = 576 B/row
    kFlashSample_16B = 1,  ///< 16 B/row {max_val, global_id, nf_flag, _pad} (1x 128-bit BAR1 store)
};

/// 16-byte FlashSampling / Pure-Argmax per-row gather packet (1x `st.global.cs.v4.u32`).
struct alignas(16) Tp4FlashSampleRow {
    float    max_val   = -3.402823466e+38f;
    int32_t  global_id = 0x7fffffff;
    uint32_t nf_flag   = 0u;
    uint32_t _pad      = 0u;
};
static_assert(sizeof(Tp4FlashSampleRow) == 16 && alignof(Tp4FlashSampleRow) == 16,
              "Tp4FlashSampleRow must be exactly 16 B (1x 128-bit uint4)");

/// Per-shard endpoint descriptors (master is included at `shards[master_shard_idx]`).
struct Tp4HeadShardDesc {
    int      device          = -1;
    int      vocab_offset    = 0;
    int      vocab_rows      = 0;
    bool     p2p_direct      = false;   ///< True iff BAR1-P2P enabled master <-> this shard
    bool     use_relay_hop   = false;   ///< True iff bcast reaches this shard via relay_shard_idx

    // Peer-local VRAM buffers (accessible by master over BAR1 when p2p_direct == true)
    void*              d_xq          = nullptr;  ///< [max_t, q8_row_bytes] Q8_1 RX buffer in shard VRAM
    void*              d_cand_local  = nullptr;  ///< [max_t, 64] int2 Top-64 output in shard VRAM
    Tp4FlashSampleRow* d_flash_local = nullptr;  ///< [max_t] 16 B FlashSampling output in shard VRAM
    uint32_t*          d_nf_local    = nullptr;  ///< [max_t, 16] uint32_t non-finite flags in shard VRAM

    // Master-local VRAM landing slots for this shard's gather (written by peer over BAR1 or host-bounce)
    void*              d_master_cand     = nullptr; ///< [max_t, 64] int2 landing slot in master VRAM
    Tp4FlashSampleRow* d_master_flash    = nullptr; ///< [max_t] 16 B FlashSampling landing slot in master VRAM
    void*              d_master_flash_ll = nullptr; ///< [max_t * 4] uint2 (32 B/row) LL flag-in-data slot (kLlUint2Flash)
    uint32_t*          d_master_nf       = nullptr; ///< [max_t, 16] uint32_t non-finite landing slot in master VRAM

    // Device-resident semaphores & monotonic in-graph epoch counters (NEVER frozen host scalar gen!)
    uint32_t* d_peer_bcast_sem      = nullptr;   ///< Peer local VRAM sem (master st.release.sys -> peer polls)
    uint32_t* d_peer_bcast_epoch    = nullptr;   ///< Peer local VRAM monotonic expected epoch (bumped in-graph)
    uint32_t* d_peer_gather_epoch   = nullptr;   ///< Peer local VRAM monotonic gather epoch (bumped in-graph)
    uint32_t* d_master_gather_sem   = nullptr;   ///< Master local VRAM sem (peer st.release.sys -> master polls)
    uint32_t* d_peer_cta_ctr        = nullptr;   ///< Peer local VRAM arrival counter (zero-initialized)

    // Fail-closed non-P2P host-bounce buffers (WC payloads + separate coherent non-WC 64B-padded flags)
    void*     h_xq_wc_bounce        = nullptr;   ///< cudaHostAllocWriteCombined [max_t, q8_row_bytes]
    void*     h_gather_wc_bounce    = nullptr;   ///< cudaHostAllocWriteCombined [max_t, 576 B]
    uint32_t* h_flag_coherent       = nullptr;   ///< Non-WC coherent 64B-padded flag (PORTABLE|DEVICEMAP)

    // Narrow CUDA events for kGraphEvents (MUST be created under OnDevice(recorder_gpu)!)
    void*     ev_bcast_ready        = nullptr;   ///< cudaEvent_t created on master_device (or relay device)
    void*     ev_gather_ready       = nullptr;   ///< cudaEvent_t created on shard.device
};

/// Full TP2/TP3/TP4 Vocab-Sharded Head Transport Plan (all buffers pre-allocated outside capture).
struct Tp4HeadTransportPlan {
    int               master_device      = 0;
    int               n_shards           = 0;     ///< Valid: 2, 3, or 4
    int               master_shard_idx   = 0;     ///< Index in shards[] belonging to master_device
    int               relay_shard_idx    = -1;    ///< Optional 2-hop relay shard for T >= 16 (-1 = direct 1->N)
    int               max_t              = 16;
    int               q8_row_bytes       = 2304;  ///< (N / 32) * 36 B = 64 * 36 = 2304 B for N=2048
    Tp4SyncMode       sync_mode          = Tp4SyncMode::kGraphEvents;
    Tp4HeadGatherMode gather_mode        = Tp4HeadGatherMode::kTopk64_576B;

    // Master-local device-resident monotonic epochs & arrival counters (bumped in-graph; zero host scalar gen!)
    uint32_t*        d_master_bcast_epoch  = nullptr; ///< Master local VRAM monotonic bcast epoch
    uint32_t*        d_master_gather_epoch = nullptr; ///< Master local VRAM monotonic gather expected epoch
    uint32_t*        d_master_cta_ctr      = nullptr; ///< Master local VRAM arrival counter (zero-initialized)
    uint32_t*        d_relay_cta_ctr       = nullptr; ///< Relay local VRAM arrival counter (optional 2-hop)
    uint32_t*        d_relay_epoch         = nullptr; ///< Relay local VRAM monotonic epoch (optional 2-hop)

    // Anti-Xid mapped abort/fault control block & watchdog timeout
    Bar1P2pHostCtrl* m_ctrl     = nullptr;
    uint64_t         timeout_ns = 5000000000ull;

    Tp4HeadShardDesc shards[kTp4MaxShards]{};
};

/// Epilogue BAR1-P2P Q8_1 broadcast binding registered by the sharded LM-head owner and consumed
/// by `output_hc` (`decode_hc_up_mix_exact_q8_kernel`) during CUDA Graph capture.
/// Both `d_saved_xq` and individual `peer_d_xq[p]` entries are nullable (skipped when null) and
/// support both peer BAR1 VRAM and mapped Write-Combined host destinations via posted `st.global.cs.u32`
/// followed by mandatory `fence.acq_rel.sys` before `ev_xq_ready`.
struct Tp4HeadEpilogueBcastBinding {
    const void* owner_key         = nullptr;  ///< NativeHead* / head_key (nullptr = wildcard binding)
    int         master_device     = -1;
    int         max_t             = 0;        ///< Bound row capacity (e.g. 64)
    int         q8_row_bytes      = 2304;     ///< Must equal (2048/32)*36 = 2304 B
    void*       d_saved_xq        = nullptr;  ///< Optional master saved Q8_1 buffer [max_t, 2304 B] (4B-aligned)
    void*       peer_d_xq[3]      = {nullptr, nullptr, nullptr};  ///< Optional peer RX buffers [max_t, 2304 B]
    int         n_peers           = 0;        ///< 0..3 peer slots configured in peer_d_xq[]
    bool        all_p2p_direct    = false;    ///< True iff zero host-bounce peers require separate D2H before ev_xq_ready
    Tp4SyncMode sync_mode         = Tp4SyncMode::kGraphEvents;
    void*       ev_xq_ready       = nullptr;  ///< cudaEvent_t created under OnDevice(master_device)
    uint32_t*   d_done_cnt        = nullptr;  ///< Local VRAM multi-CTA counter (kBar1LocalSem only)
    uint32_t*   d_bcast_epoch     = nullptr;  ///< Device-resident monotonic epoch (kBar1LocalSem only)
    uint32_t*   peer_bcast_sem[3] = {nullptr, nullptr, nullptr};  ///< Peer local VRAM semaphores (kBar1LocalSem only)
    int         n_sem             = 0;        ///< 0 for kGraphEvents; 1..3 for kBar1LocalSem
};

/// One-shot consumption receipt returned to the sharded LM-head dispatcher after `output_hc` completes.
struct Tp4HeadEpilogueBcastConsumed {
    bool        saved_xq_done        = false;
    uint32_t    peer_written_mask    = 0u;     ///< Bit p == 1 iff peer_d_xq[p] was written by output_hc
    bool        all_peers_done       = false;  ///< True iff all n_peers were written and all_p2p_direct == true
    bool        ev_xq_ready_recorded = false;  ///< True iff ev_xq_ready was already recorded on stream
    Tp4SyncMode sync_mode            = Tp4SyncMode::kGraphEvents;
};

/// Thread-safe epilogue broadcast binding & one-shot receipt registry (implemented in core/tp4_head_epilogue_bcast_agx.cpp).
void tp4_head_bind_epilogue_bcast_agx(const Tp4HeadEpilogueBcastBinding& binding) noexcept;
void tp4_head_unbind_epilogue_bcast_agx(int master_device, const void* owner_key = nullptr) noexcept;
void tp4_head_reset_epilogue_bcast_pending_agx(int master_device) noexcept;
bool tp4_head_lookup_epilogue_bcast_agx(int master_device, const void* owner_key,
                                        Tp4HeadEpilogueBcastBinding& out) noexcept;
void tp4_head_note_epilogue_bcast_done_agx(int master_device, const void* owner_key,
                                           void* stream, const void* xq_ptr, int h0, int T,
                                           const Tp4HeadEpilogueBcastConsumed& info) noexcept;
bool tp4_head_consume_epilogue_bcast_done_agx(int master_device, void* stream, const void* xq_ptr,
                                              int h0, int T,
                                              Tp4HeadEpilogueBcastConsumed* out = nullptr,
                                              const void* owner_key = nullptr) noexcept;

namespace cuda {

/// 1. Master Q8_1 `xq` BAR1-P2P multicast to all P2P-direct peers (`st.global.cs.v4.u32` + `fence.acq_rel.sys`).
///    - In `kBar1LocalSem`: bumps `*plan.d_master_bcast_epoch` in-graph and publishes via `st.release.sys`.
///    - In `kGraphEvents`: records narrow `ev_bcast_ready` on `master_stream` (under master context).
///    - Non-P2P peers (`!p2p_direct`) use fail-closed WC host-bounce copy (one-shot VRAM pull on peer).
///    - If `relay_shard_idx >= 0 && T >= 16` and relay peer is P2P-direct, pushes only to relay + direct peers;
///      call `tp4_head_relay_bcast_bar1_agx` on relay stream to forward to `use_relay_hop` downstream peers.
bool tp4_head_bcast_q8_bar1_agx(const Tp4HeadTransportPlan& plan,
                                const void* master_xq,
                                int h0, int T,
                                void* master_stream) noexcept;

/// 1b. Optional 2-hop relay forward (`relay_shard_idx -> use_relay_hop peers`) for `T >= 16`.
bool tp4_head_relay_bcast_bar1_agx(const Tp4HeadTransportPlan& plan,
                                   int h0, int T,
                                   void* relay_stream) noexcept;

/// 2. Peer shard wait for broadcast readiness (and one-shot WC->VRAM pull when `!p2p_direct`).
///    - In `kBar1LocalSem`: relaxed-poll-single-acquire wait on local `d_peer_bcast_sem >= ++*d_peer_bcast_epoch`.
///    - In `kGraphEvents`: `cudaStreamWaitEvent(peer_stream, ev_bcast_ready)`.
bool tp4_head_peer_wait_bcast_agx(const Tp4HeadTransportPlan& plan,
                                  int shard_idx, int h0, int T,
                                  void* peer_stream) noexcept;

/// 3. Peer shard single-launch 128-bit BAR1-P2P push of reduced gather packet directly into master VRAM:
///    - `kTopk64_576B`: 512 B Top-64 int2 + 64 B nf[16] = 576 B/row.
///    - `kFlashSample_16B`: 16 B/row Tp4FlashSampleRow (1x uint4 store/row).
///    - In `kBar1LocalSem`: bumps `*d_peer_gather_epoch` in-graph and publishes via `st.release.sys`.
///    - In `kGraphEvents`: records `ev_gather_ready` on `peer_stream`.
bool tp4_head_push_gather_bar1_agx(const Tp4HeadTransportPlan& plan,
                                   int shard_idx, int h0, int T,
                                   void* peer_stream) noexcept;

/// 4. Master wait for all peer shards to complete gather push (and pull any host-bounce shards).
///    - In `kBar1LocalSem`: single relaxed-poll-single-acquire kernel checking all peer `d_master_gather_sem`
///      against `++*d_master_gather_epoch`.
///    - In `kGraphEvents`: `cudaStreamWaitEvent(master_stream, shard.ev_gather_ready)` for all peers.
bool tp4_head_master_wait_peers_agx(const Tp4HeadTransportPlan& plan,
                                    int h0, int T,
                                    void* master_stream) noexcept;

/// 5. Exact 0.0-ULP register-only Batcher warp bitonic 4->2->1 Top-64 merge (18 warp shuffles, < 0.2 us):
///    - Merges `n_shards` in {2, 3, 4} sorted descending `[T, 64]` int2 candidate tables (coherent loads,
///      ZERO `ld.global.nc` on peer-written RX buffers!).
///    - Canonicalizes `-0.0f -> +0.0f`, enforces `(av > bv) || (av == bv && ai < bi)`, OR-reduces `nf[16]`
///      across all shards into `m_nf_out`, computes optional `out_entropy_p1`, and sets `all_masked_out`
///      without ever producing NaN.
bool tp4_head_merge4_0ulp_agx(const void* const master_cands[kTp4MaxShards],
                              const uint32_t* const master_nfs[kTp4MaxShards],
                              int n_shards, int T, int full_n_vocab,
                              int32_t* out_ids, float* out_vals,
                              int32_t* argmax_out, uint32_t* m_nf_out,
                              float* out_entropy_p1, uint32_t* all_masked_out,
                              void* master_stream) noexcept;

/// 6. Exact 0.0-ULP 4-way 16 B/row FlashSampling / Pure-Argmax merge (`n_shards` in {2, 3, 4}):
///    - Coherent loads (ZERO `ld.global.nc`), canonical `-0.0f -> +0.0f`, exact `(av > bv) || (av == bv && ai < bi)`,
///      OR-reduces `nf_flag` across shards, and handles `all_masked_out` with zero NaNs.
bool tp4_head_merge4_flashsample_0ulp_agx(const Tp4FlashSampleRow* const master_flash[kTp4MaxShards],
                                          int n_shards, int T, int full_n_vocab,
                                          int32_t* argmax_out, float* max_val_out,
                                          uint32_t* nf_out, uint32_t* all_masked_out,
                                          void* master_stream) noexcept;

/// 7. Standalone direct zero-fence `kLlUint2Flash` push helper for 16 B/row FlashSampling gather
///    (zero `Tp4HeadTransportPlan` boilerplate; 0 spills, `MEMBAR == 0`, verbatim 32-bit raw transfer).
bool tp4_head_push_flash16_ll_uint2_agx(const void* src_flash16_h0,
                                        void* dst_master_ll_h0,
                                        int T,
                                        uint32_t* d_peer_gather_epoch,
                                        void* peer_stream) noexcept;

/// 8. Standalone direct zero-fence `kLlUint2Flash` master wait + verbatim 32-bit unpack helper
///    (0 spills, `MEMBAR == 0`, Anti-Xid abort & `%globaltimer` watchdog).
bool tp4_head_wait_unpack_flash16_ll_uint2_agx(const void* const src_ll_h0[kTp4MaxShards],
                                               void* const dst_flash16_h0[kTp4MaxShards],
                                               int n_peers,
                                               int T,
                                               uint32_t* d_master_gather_epoch,
                                               const Bar1P2pHostCtrl* m_ctrl,
                                               uint64_t timeout_ns,
                                               void* master_stream) noexcept;

}  // namespace cuda

using cuda::tp4_head_push_flash16_ll_uint2_agx;
using cuda::tp4_head_wait_unpack_flash16_ll_uint2_agx;

}  // namespace strata::agx
