// include/strata/agx/ext_prefill.hpp - Lane A opaque extension state structs for Prefill & Gemm.
//
// Isolated from `engine/include/strata/agx/ext_state.hpp` so Lane A merges with zero conflicts
// against Lanes B/C. Phase 6 may embed `PrefillLaneAState` directly inside `strata::agx::PrefillExt`
// or keep the side-table accessor in `engine/src/agx/core/prefill_agx.cpp`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::agx::prefill {

/// Maximum ring windows supported by STRATA_QWEN4_PF_ASYNC_RING_WINS.
static constexpr int kMaxAsyncRingWins = 4;

/// Per-Prefill stage state owned by Lane A (`PF_ASYNC_PP4` staged prefill + partial P2P).
struct PrefillLaneAState {
    int device = -1;

    // Dedicated non-blocking copy streams (created lazily on first staged handoff).
    void* d2h_stream = nullptr;
    void* h2d_stream = nullptr;

    // Per-slot hardware events (cudaEvent_t stored opaquely for host-header C++20 portability).
    void* comp_done_ev[kMaxAsyncRingWins] = {};
    void* d2h_done_ev[kMaxAsyncRingWins] = {};
    void* h2d_done_ev[kMaxAsyncRingWins] = {};
    void* recv_consumed_ev[kMaxAsyncRingWins] = {};
    bool slot_in_flight[kMaxAsyncRingWins] = {};

    // Per-slot compressed handoff staging (lazy-allocated; 0=FP32, 1=BF16, 2=Q8_0).
    void* pack_dev[kMaxAsyncRingWins] = {};
    size_t pack_dev_bytes[kMaxAsyncRingWins] = {};
    void* unpack_dev[kMaxAsyncRingWins] = {};
    size_t unpack_dev_bytes[kMaxAsyncRingWins] = {};
    bool pack_in_flight[kMaxAsyncRingWins] = {};

    // Ring cursor & effective window count.
    struct PendingRxEntry {
        bool valid = false;
        int slot = -1;
        void* ev = nullptr;             // Producer's d2h_done_ev handed to consumer
        const float* host = nullptr;
        int64_t rows = 0;
        int fmt = 0;                    // 0=FP32, 1=BF16, 2=Q8_0, 3=P2P-direct
        bool p2p = false;
    };
    int ring_wins = 2;
    int tx_slot = 0;
    PendingRxEntry pending_rx[kMaxAsyncRingWins] = {};

    // Cached partial-P2P capability probe to direct successor stage.
    int peer_dev = -1;
    bool peer_probed = false;
    bool peer_ok = false;

    bool logged_banner = false;
    bool logged_tx_banner = false;
};

/// Dynamic piped read piece (ported from 4be7c9604:batch_read.hpp):
/// When active_decodes == 0 or prompt_tokens <= 2048, returns 0 so Prefill::run()
/// processes the full prompt in one pipelined call without per-4096t drain bubbles.
inline int64_t dynamic_piped_read_piece(int64_t piece_tokens, int64_t chunk,
                                        int active_decodes, int64_t prompt_tokens) noexcept {
    if (prompt_tokens <= 2048 || active_decodes <= 0) return 0;
    const int64_t c = chunk > 0 ? chunk : 1;
    int64_t target = (active_decodes == 1) ? 2048 : 1024;
    if (piece_tokens > 0 && piece_tokens < target) target = piece_tokens;
    int64_t n_chunks = target / c;
    if (n_chunks < 1) n_chunks = 1;
    if (n_chunks > 64) n_chunks = 64;
    return n_chunks * c;
}

/// Resolves effective async PP4 ring window count given requested wins, per-slot bytes, and budget.
/// Pure host helper (unit-tested without a GPU).
inline int resolve_pf_async_ring_wins(int requested_wins, std::size_t slot_bytes,
                                      std::size_t budget_bytes = 256ull << 20) noexcept {
    if (requested_wins < 2 || slot_bytes == 0) return 0;
    const int capped = requested_wins > kMaxAsyncRingWins ? kMaxAsyncRingWins : requested_wins;
    int eff = capped;
    while (eff >= 2 && static_cast<std::size_t>(eff) * slot_bytes > budget_bytes) {
        --eff;
    }
    return eff >= 2 ? eff : 0;
}

/// Per-weight entry for Ada sm_89 FP8 E4M3 dense weight cache (W8_SAFE / C-04).
struct W8CacheEntry {
    const void* key = nullptr;
    int type = -1;
    int64_t n = 0;
    int64_t k = 0;
    uint8_t* w8 = nullptr;           // [N, K] E4M3
    float* d_inv_scale_w = nullptr;  // scalar or per-row [N] inverse scale
    bool per_row = false;
    int64_t logical_bytes = 0;
    int64_t phys_bytes = 0;
};

/// Per-weight entry for sm_80+ INT8 dense weight cache (FUSED_SCALE_EPILOGUE / SHEXP_IMMA / W8I8_KGRP).
struct W8ICacheEntry {
    const void* key = nullptr;
    int type = -1;
    int64_t n = 0;
    int64_t k = 0;
    int k_grp = 0;                   // 0=per-row, 32=Q8_0, 128=GDN single-head, 256=head-pair/SHEXP
    int8_t* w8i = nullptr;           // [N, K] int8
    float* d_scale_w = nullptr;      // [N] or [N * (K / k_grp)] FP32 scales
    int64_t bytes = 0;
};

/// Per-Gemm instance extension state owned by `gemm_fp8_e4m3_agx.cu`.
struct GemmLaneAState {
    int device = -1;
    int cc = 0;

    // cuBLASLt opaque handles (allocated lazily on sm_89+ when FP8 cache is enabled).
    void* lt_handle = nullptr;
    void* lt_pref = nullptr;
    uint16_t* scratch = nullptr;
    int64_t scratch_elems = 0;
    void* workspace = nullptr;
    size_t ws_bytes = 0;

    // Persistent dense weight caches.
    std::vector<W8CacheEntry> w8_entries;
    std::vector<W8ICacheEntry> w8i_entries;
    int64_t w8_used = 0;
    int64_t w8_phys_used = 0;
    int64_t w8_scale_bytes = 0;
    int64_t w8i_used = 0;
    uint64_t fb_boot_eff = 0;
    bool fb_boot_captured = false;
    bool w8_frozen = false;

    // Reusable activation quantization & temporary INT32/FP32 output buffers.
    void* x_buf = nullptr;
    size_t x_cap = 0;
    void* x_scale_buf = nullptr;
    size_t x_scale_cap = 0;
    void* y_i32_buf = nullptr;
    size_t y_i32_cap = 0;

    // Activation cache invalidation stamp (tracks both explicit invalidate_x_cache and act_write_epoch).
    const void* cached_x = nullptr;
    int64_t cached_T = 0;
    int64_t cached_K = 0;
    int cached_kgrp = -1;
    const void* cached_stream = nullptr;
    uint64_t cached_act_epoch = 0;
    uint64_t last_upstream_act_epoch = 0;

    // One-time diagnostic flags.
    bool logged_sm86_fp8_guard = false;
    bool logged_w8_safe = false;
    bool logged_kgrp128 = false;
    bool logged_shexp_imma = false;
    bool logged_fused_epilogue = false;

    // Retired device pointers (when STRATA_QWEN4_PF_POOL_BARRIERS=1).
    std::vector<void*> retired_ptrs;
};

}  // namespace strata::agx::prefill
