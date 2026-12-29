#pragma once
// include/strata/agx/gpu_sam_trie.hpp - < 32 MiB GPU-Resident Lock-Free Rolling N-Gram Hash-Trie
// for 0-CPU-Sync Lookahead Drafting (`STRATA_GPU_SAM_TRIE=1`, default=0).
//
// Eliminates the CPU D2H verdict round-trip + host-side SuffixDrafter tree traversal by keeping
// per-slot 262K rolling token histories (24-bit packed, covering vocab <= 16.7M with 67x headroom
// over Qwen4's 248,320 vocab) and a shared 2^20 (1,048,576-entry, 2^18 x 4-way L2-sector-aligned)
// lock-free 64-bit open-addressed N-gram hash-trie strictly inside GPU VRAM:
//
//   - Per-slot 262,144-token 24-bit ring x 24 slots : 18,874,368 B (18.0000 MiB)
//   - Shared 2^20 x 64-bit 4-way hash-trie table    :  8,388,608 B ( 8.0000 MiB)
//   - Per-slot 64 B metadata + 64 B lookup out + 64B:      3,136 B ( 0.0030 MiB)
//   - Total per-GPU VRAM footprint (24 slots)       : 27,266,112 B (26.0030 MiB < 28 MiB <= 32 MiB)
//
// Design invariants:
//   1. Opt-in `STRATA_GPU_SAM_TRIE=1` (default=0): zero allocations or launches when off.
//   2. 100% CUDA-Graph-capturable: `ingest_accepted`, `lookup_drafts`, and `reset_slots` perform
//      zero host syncs, zero allocations, and zero cudaMemset inside capture.
//   3. Zero cross-slot contamination: `(slot_id, epoch, order_idx)` are mixed into BOTH the 18-bit
//      set index and 32-bit signature tag, explicitly packed into bits [31:25] of every 64-bit
//      entry, and verified token-by-token against the owning slot's ring window (up to 32-token LCS).
//   4. O(1) lock-free abort/reset: bumping `slot_meta[s].epoch` invalidates all prior entries for
//      slot `s` in 1 cache line without clearing the 8 MiB table or disturbing the other 23 slots.
//   5. Exact CPU/GPU algorithmic parity: all hashing, 64-bit packing, 24-bit ring I/O, 4-way
//      replacement, and 64-bit candidate scoring live in shared __host__ __device__ helpers below.

#include "strata/agx/env.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__)
#define STRATA_AGX_SAM_HD __host__ __device__ __forceinline__
#else
#define STRATA_AGX_SAM_HD inline
#endif

namespace strata::agx {

// =================================================================================================
// 1. Compile-Time Geometry & Strict < 28 MiB / <= 32 MiB VRAM Budget Constants
// =================================================================================================

inline constexpr uint32_t kGpuSamMaxSlots          = 24u;
inline constexpr uint32_t kGpuSamSharedSlotId      = 31u;                          // Reserved 5-bit slot ID for tenant-scoped shared swarm corpus
inline constexpr uint32_t kGpuSamNoTenantKey       = 0u;                           // Fail-closed unscoped sentinel: never ingests/reads slot_id=31 under strict tenant isolation
inline constexpr bool     kGpuSamThinkEarlyExitDefault = false;                    // Hard policy: <think> lcs_len early-exit is NEVER enabled by default (requires Tier-3 McNemar)
inline constexpr uint32_t kGpuSamRingLog2          = 18u;
inline constexpr uint32_t kGpuSamRingCap           = 1u << kGpuSamRingLog2;        // 262,144 tokens / slot (default single-tree)
inline constexpr uint32_t kGpuSamRingMask          = kGpuSamRingCap - 1u;          // 0x3FFFFu
inline constexpr uint32_t kGpuSamTokenBytes        = 3u;                           // 24-bit packed token ID
inline constexpr uint32_t kGpuSamInvalidTok24      = 0xFFFFFFu;                    // Sentinel for invalid/<0 token
inline constexpr uint32_t kGpuSamMaxPos24          = 0xFFFFF0u;                    // Safe 24-bit logical position cap
inline constexpr uint32_t kGpuSamInvalidPos        = 0xFFFFFFFFu;

// Zero-extra-VRAM Arctic Dual-Tree partition carved inside the exact same 18.00 MiB ring buffer:
//   [ 0.00 ..  9.00 MiB) : 24 local slots x 131,072 (2^17) tokens x 3 B = 9.00 MiB
//   [ 9.00 .. 12.00 MiB) : 1,048,576 (2^20) cross-agent shared ring x 3 B = 3.00 MiB
//   [12.00 .. 16.00 MiB) : 1,048,576 x uint32_t per-token adapter_epoch = 4.00 MiB
//   [16.00 .. 16.00 MiB+64B) : GpuSamSharedMeta (64 B)
// Total used = 16.0001 MiB <= 18.0000 MiB -> 0 extra VRAM, total arena remains exactly 26.0030 MiB (< 28 MiB)!
inline constexpr uint32_t kGpuSamArcticLocalLog2         = 17u;
inline constexpr uint32_t kGpuSamArcticLocalCap          = 1u << kGpuSamArcticLocalLog2;        // 131,072 tokens / slot
inline constexpr uint32_t kGpuSamArcticLocalMask         = kGpuSamArcticLocalCap - 1u;          // 0x1FFFFu
inline constexpr uint64_t kGpuSamArcticLocalBytesPerSlot = static_cast<uint64_t>(kGpuSamArcticLocalCap) * kGpuSamTokenBytes;
inline constexpr uint32_t kGpuSamArcticSharedLog2        = 20u;
inline constexpr uint32_t kGpuSamArcticSharedCap         = 1u << kGpuSamArcticSharedLog2;       // 1,048,576 shared tokens
inline constexpr uint32_t kGpuSamArcticSharedMask        = kGpuSamArcticSharedCap - 1u;         // 0xFFFFFu
inline constexpr uint64_t kGpuSamArcticSharedRingOffset  = static_cast<uint64_t>(kGpuSamMaxSlots) * kGpuSamArcticLocalBytesPerSlot;
inline constexpr uint64_t kGpuSamArcticSharedRingBytes   = static_cast<uint64_t>(kGpuSamArcticSharedCap) * kGpuSamTokenBytes;
inline constexpr uint64_t kGpuSamArcticSharedEpochOffset = kGpuSamArcticSharedRingOffset + kGpuSamArcticSharedRingBytes;
inline constexpr uint64_t kGpuSamArcticSharedEpochBytes  = static_cast<uint64_t>(kGpuSamArcticSharedCap) * sizeof(uint32_t);
inline constexpr uint64_t kGpuSamArcticSharedMetaOffset  = kGpuSamArcticSharedEpochOffset + kGpuSamArcticSharedEpochBytes;
inline constexpr uint32_t kGpuSamArcticMaxPrefix         = 7u;                                  // Up to 7 local context tokens prepended per disjoint CTA slice

inline constexpr uint32_t kGpuSamTableLog2         = 20u;
inline constexpr uint32_t kGpuSamTableEntries      = 1u << kGpuSamTableLog2;       // 1,048,576 x 8 B = 8.00 MiB
inline constexpr uint32_t kGpuSamNumWays           = 4u;                           // 4 x 8 B = 32 B (1 GPU L2 sector)
inline constexpr uint32_t kGpuSamNumSets           = kGpuSamTableEntries / kGpuSamNumWays;  // 262,144 sets
inline constexpr uint32_t kGpuSamSetMask           = kGpuSamNumSets - 1u;          // 0x3FFFFu

inline constexpr int      kGpuSamNumOrders         = 4;                            // {8, 6, 4, 3} longest-first
inline constexpr int      kGpuSamMaxLcs            = 32;                           // Exact backward LCS cap
inline constexpr int      kGpuSamMaxDrafts         = 12;                           // Max lookahead continuation drafts
inline constexpr int      kGpuSamMaxIngestStep     = 32;                           // Max accepted tokens/verify step
inline constexpr int      kGpuSamDefaultMinLcs     = 6;                            // Matches piped_spec::kDefaultMinSamLcs
inline constexpr int      kGpuSamDefaultMinDrafts  = 3;                            // Matches piped_spec::kDefaultMinSamChainDrafts

inline constexpr uint64_t kGpuSamEntryKeyMask      = 0xFFFFFFFFFF000000ull;        // [63:24]: tag32|slot5|order2|valid1
inline constexpr uint64_t kGpuSamTargetVramBytes   = 28ull * 1024ull * 1024ull;    // < 28 MiB target
inline constexpr uint64_t kGpuSamMaxVramBytes      = 32ull * 1024ull * 1024ull;    // <= 32 MiB hard ceiling

// =================================================================================================
// 2. Cache-Line Aligned GPU Metadata, Lookup Output, Arena View & Batch Descriptors
// =================================================================================================

struct alignas(64) GpuSamSlotMeta {
    uint32_t total_len;          ///< Monotonic logical tokens ingested into this slot's ring
    uint32_t epoch;              ///< Monotonic reset/abort generation (O(1) stale-bucket invalidation)
    uint32_t last_match_pos;     ///< Last matched historical end_pos (kGpuSamInvalidPos = none)
    uint32_t last_match_len_at;  ///< `total_len` when `last_match_pos` was recorded (sequential cursor hint)
    uint32_t last_lcs;           ///< Last matched LCS length
    uint32_t active;             ///< 1 when slot holds active session, 0 when idle/reset
    uint32_t pad[10];
};
static_assert(sizeof(GpuSamSlotMeta) == 64, "GpuSamSlotMeta must be 1 cache line (64 B)");

struct alignas(64) GpuSamLookupResult {
    int32_t  draft_toks[kGpuSamMaxDrafts]; ///< Lookahead continuation token IDs [0..n_drafts-1]
    int32_t  n_drafts;                     ///< Valid draft count produced (0..k_draft)
    int32_t  lcs_len;                      ///< Exact matched suffix length (0..32)
    uint32_t matched_flag;                 ///< 1 iff confident hit (lcs >= min_lcs && n_drafts >= min_drafts)
    uint32_t match_pos;                    ///< Logical end_pos of winning match in ring (kGpuSamInvalidPos if miss)
};
static_assert(sizeof(GpuSamLookupResult) == 64, "GpuSamLookupResult must be 1 cache line (64 B)");

struct alignas(64) GpuSamGroupFlag {
    uint32_t all_matched;        ///< 1 iff every active slot in lookup batch achieved matched_flag == 1
    uint32_t matched_count;      ///< Number of confident-hit slots in batch
    uint32_t active_count;       ///< Number of slots evaluated in batch
    uint32_t pad[13];
};
static_assert(sizeof(GpuSamGroupFlag) == 64, "GpuSamGroupFlag must be 1 cache line (64 B)");

struct alignas(64) GpuSamSharedMeta {
    uint32_t total_len;          ///< Monotonic atomic write cursor in shared 1M ring
    uint32_t adapter_epoch;      ///< Current tenant/LoRA adapter epoch
    uint32_t valid_min_pos;      ///< Lower bound of valid readable positions (advanced on reset/wrap)
    uint32_t active;             ///< 1 when Arctic shared dual-tree corpus is active
    uint32_t pad[12];
};
static_assert(sizeof(GpuSamSharedMeta) == 64, "GpuSamSharedMeta must be 1 cache line (64 B)");

inline constexpr uint64_t kGpuSamRingBytesPerSlot  = static_cast<uint64_t>(kGpuSamRingCap) * kGpuSamTokenBytes;
inline constexpr uint64_t kGpuSamRingTotalBytes    = static_cast<uint64_t>(kGpuSamMaxSlots) * kGpuSamRingBytesPerSlot;
inline constexpr uint64_t kGpuSamTableBytes        = static_cast<uint64_t>(kGpuSamTableEntries) * sizeof(uint64_t);
inline constexpr uint64_t kGpuSamMetaBytes         = static_cast<uint64_t>(kGpuSamMaxSlots) * sizeof(GpuSamSlotMeta);
inline constexpr uint64_t kGpuSamOutBytes          = static_cast<uint64_t>(kGpuSamMaxSlots) * sizeof(GpuSamLookupResult);
inline constexpr uint64_t kGpuSamGroupFlagBytes    = sizeof(GpuSamGroupFlag);
inline constexpr uint64_t kGpuSamTotalVramBytes    =
    kGpuSamRingTotalBytes + kGpuSamTableBytes + kGpuSamMetaBytes + kGpuSamOutBytes + kGpuSamGroupFlagBytes;

static_assert(kGpuSamRingBytesPerSlot == 786432ull, "262K x 3B per slot = 768 KiB");
static_assert(kGpuSamRingTotalBytes == 18874368ull, "24 slots x 768 KiB = 18.00 MiB");
static_assert(kGpuSamArcticSharedMetaOffset + sizeof(GpuSamSharedMeta) <= kGpuSamRingTotalBytes,
              "Arctic Dual-Tree shared partition must fit with 0 extra VRAM inside existing 18 MiB ring");
static_assert(kGpuSamTableBytes == 8388608ull, "2^20 x 8B = 8.00 MiB");
static_assert(kGpuSamTotalVramBytes == 27266112ull, "Exact 26.0030 MiB footprint");
static_assert(kGpuSamTotalVramBytes < kGpuSamTargetVramBytes, "GPU SAM trie must stay strictly under 28 MiB");
static_assert(kGpuSamTotalVramBytes <= kGpuSamMaxVramBytes, "GPU SAM trie must stay strictly under 32 MiB");

struct GpuSamTrieDevView {
    uint8_t*            ring          = nullptr;  ///< [18.00 MiB] local rings (and Arctic shared carveout when shared_active=1)
    uint64_t*           table         = nullptr;  ///< [2^20] packed 64-bit buckets (8.00 MiB)
    GpuSamSlotMeta*     meta          = nullptr;  ///< [24] 64 B slot metadata
    GpuSamLookupResult* out           = nullptr;  ///< [24] 64 B slot lookup results
    GpuSamGroupFlag*    group_flag    = nullptr;  ///< [1]  64 B atomic-free group skip flag
    uint32_t            shared_active = 0u;       ///< 1 when STRATA_GPU_SAM_ARCTIC_SHARED=1 partition is active

    STRATA_AGX_SAM_HD bool valid() const noexcept {
        return ring != nullptr && table != nullptr && meta != nullptr && out != nullptr;
    }

    STRATA_AGX_SAM_HD uint32_t local_ring_cap() const noexcept {
        return (shared_active != 0u) ? kGpuSamArcticLocalCap : kGpuSamRingCap;
    }
    STRATA_AGX_SAM_HD uint32_t local_ring_mask() const noexcept {
        return (shared_active != 0u) ? kGpuSamArcticLocalMask : kGpuSamRingMask;
    }
    STRATA_AGX_SAM_HD uint8_t* local_ring_ptr(uint32_t slot_id) const noexcept {
        const size_t stride = (shared_active != 0u)
                                  ? static_cast<size_t>(kGpuSamArcticLocalBytesPerSlot)
                                  : static_cast<size_t>(kGpuSamRingBytesPerSlot);
        return ring + static_cast<size_t>(slot_id) * stride;
    }
    STRATA_AGX_SAM_HD uint8_t* shared_ring_ptr() const noexcept {
        return ring + static_cast<size_t>(kGpuSamArcticSharedRingOffset);
    }
    STRATA_AGX_SAM_HD uint32_t* shared_epoch_ptr() const noexcept {
        return reinterpret_cast<uint32_t*>(ring + static_cast<size_t>(kGpuSamArcticSharedEpochOffset));
    }
    STRATA_AGX_SAM_HD GpuSamSharedMeta* shared_meta_ptr() const noexcept {
        return reinterpret_cast<GpuSamSharedMeta*>(ring + static_cast<size_t>(kGpuSamArcticSharedMetaOffset));
    }
};

struct GpuSamIngestBatch {
    const int32_t* verdict_toks[kGpuSamMaxSlots] = {}; ///< Per-slot GPU verdict token buffer [0..n_acc-1]
    const int32_t* n_acc_dev[kGpuSamMaxSlots]    = {}; ///< Per-slot GPU accepted count ptr (nullptr -> fixed_n_acc[i])
    int32_t        fixed_n_acc[kGpuSamMaxSlots]  = {}; ///< Fallback fixed accepted count when n_acc_dev[i] == nullptr
    int32_t        max_n_acc[kGpuSamMaxSlots]    = {}; ///< Per-slot upper clamp (<= kGpuSamMaxIngestStep)
    uint8_t        slot_ids[kGpuSamMaxSlots]     = {}; ///< Slot index in [0..23]
    int32_t        n_slots                       = 0;  ///< Active slots in batch (1..24)
    uint32_t       adapter_epoch                 = 1u; ///< Legacy batch-wide LoRA/model epoch fallback (used when tenant_keys[i]==0 && !strict_tenant_isolation)
    uint32_t       tenant_keys[kGpuSamMaxSlots]  = {}; ///< Per-slot 32-bit tenant key for slot_id=31 isolation (0 = unscoped)
    uint8_t        arctic_shared                 = 0u; ///< 1 = also ingest into shared 1M ring (disjoint CTA slices)
    uint8_t        strict_tenant_isolation       = 0u; ///< 1 = fail-closed: tenant_keys[i]==0 skips shared slot_id=31 completely (0 cross-tenant bleed)
};
static_assert(sizeof(GpuSamIngestBatch) <= 1024, "GpuSamIngestBatch must stay well below sm_86 4KB param limit");

struct GpuSamLookupBatch {
    int32_t*  verify_tok_dst[kGpuSamMaxSlots] = {}; ///< Optional GPU verify input token buffer for slot i
    uint32_t* verify_matched_dst              = nullptr; ///< Optional GPU [n_slots] matched_flag output
    int32_t*  verify_ndrafts_dst              = nullptr; ///< Optional GPU [n_slots] n_drafts output
    uint32_t* group_all_matched_dst           = nullptr; ///< Optional GPU [1] full-group blk.40 skip flag
    int32_t   k_draft[kGpuSamMaxSlots]        = {}; ///< Requested lookahead drafts per slot (0..kGpuSamMaxDrafts)
    uint8_t   slot_ids[kGpuSamMaxSlots]       = {}; ///< Slot index in [0..23]
    uint8_t   draft_dst_offset                = 1u; ///< Offset into verify_tok_dst[i] (1 = after base tok, 0 = direct)
    uint8_t   only_write_on_confident         = 1u; ///< 1 = only overwrite verify_tok_dst when matched_flag == 1
    uint8_t   arctic_shared                   = 0u; ///< 1 = probe shared 1M corpus if shared_lcs >= max(6, local_lcs+1)
    uint8_t   strict_tenant_isolation         = 0u; ///< 1 = fail-closed: tenant_keys[i]==0 skips shared slot_id=31 lookup completely
    int32_t   min_match                       = 3;  ///< Minimum match length (3..8)
    int32_t   min_lcs_confident               = kGpuSamDefaultMinLcs;
    int32_t   min_drafts_confident            = kGpuSamDefaultMinDrafts;
    int32_t   n_slots                         = 0;  ///< Active slots in batch (1..24)
    uint32_t  adapter_epoch                   = 1u; ///< Legacy batch-wide epoch fallback (used when tenant_keys[i]==0 && !strict_tenant_isolation)
    uint32_t  tenant_keys[kGpuSamMaxSlots]    = {}; ///< Per-slot 32-bit tenant key for slot_id=31 isolation (0 = unscoped)
};
static_assert(sizeof(GpuSamLookupBatch) <= 1024, "GpuSamLookupBatch must stay well below sm_86 4KB param limit");

struct GpuSamResetBatch {
    uint8_t slot_ids[kGpuSamMaxSlots] = {};
    int32_t n_slots                   = 0;
};
static_assert(sizeof(GpuSamResetBatch) <= 64, "GpuSamResetBatch must stay compact");

// =================================================================================================
// 3. Shared __host__ __device__ Hash, Pack, 24-bit Ring & 4-Way Replacement Primitives
// =================================================================================================

namespace gpu_sam {

STRATA_AGX_SAM_HD constexpr int order_len(int order_idx) noexcept {
    return (order_idx == 0) ? 8 : (order_idx == 1) ? 6 : (order_idx == 2) ? 4 : 3;
}

STRATA_AGX_SAM_HD void store_tok24(uint8_t* slot_ring, uint32_t ring_idx, int32_t tok) noexcept {
    const uint32_t v = (tok >= 0 && static_cast<uint32_t>(tok) < kGpuSamInvalidTok24)
                           ? static_cast<uint32_t>(tok)
                           : kGpuSamInvalidTok24;
    const size_t off = static_cast<size_t>(ring_idx & kGpuSamArcticSharedMask) * 3u;
    slot_ring[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
    slot_ring[off + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    slot_ring[off + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
}

STRATA_AGX_SAM_HD int32_t load_tok24(const uint8_t* slot_ring, uint32_t ring_idx) noexcept {
    const size_t off = static_cast<size_t>(ring_idx & kGpuSamArcticSharedMask) * 3u;
    const uint32_t v = static_cast<uint32_t>(slot_ring[off + 0u]) |
                       (static_cast<uint32_t>(slot_ring[off + 1u]) << 8) |
                       (static_cast<uint32_t>(slot_ring[off + 2u]) << 16);
    return (v == kGpuSamInvalidTok24) ? -1 : static_cast<int32_t>(v);
}

STRATA_AGX_SAM_HD uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

STRATA_AGX_SAM_HD uint64_t hash_step(uint64_t acc, uint32_t tok) noexcept {
    acc ^= static_cast<uint64_t>(tok) + 0x9e3779b97f4a7c15ull + (acc << 6) + (acc >> 2);
    return acc * 0x100000001b3ull;
}

STRATA_AGX_SAM_HD uint64_t hash_finalize(uint64_t acc, uint32_t slot_id,
                                         uint32_t epoch, uint32_t order_idx) noexcept {
    // Mix full 32-bit epoch/tenant_key into domain while remaining 100% bit-identical for 16-bit
    // epochs (epoch <= 0xFFFF -> upper 16 bits are 0).
    const uint64_t domain = (static_cast<uint64_t>(epoch >> 16) << 48) |
                            (static_cast<uint64_t>(epoch & 0xFFFFu) << 32) |
                            (static_cast<uint64_t>(slot_id & 0x1Fu) << 8) |
                            static_cast<uint64_t>(order_idx & 0x3u);
    return splitmix64(acc ^ splitmix64(domain ^ 0xa0761d6478bd642full));
}

/// Resolve the effective 32-bit shared-ring tenant key for batch slot `bi`:
///   - Non-zero per-slot `slot_tenant_key` always wins (enables multi-tenant concurrent batches).
///   - Under `strict_tenant_isolation=1` (`STRATA_SHARED_SWARM_SAM=1`), unscoped slots (`0u`) fail
///     closed (`kGpuSamNoTenantKey`) so they NEVER read or pollute `slot_id=31`.
///   - Under legacy `strict_tenant_isolation=0`, falls back to `batch_adapter_epoch` (`0 -> 1`).
STRATA_AGX_SAM_HD uint32_t resolve_shared_tenant_key(uint32_t slot_tenant_key,
                                                     uint32_t batch_adapter_epoch,
                                                     uint8_t strict_tenant_isolation) noexcept {
    if (slot_tenant_key != kGpuSamNoTenantKey) return slot_tenant_key;
    if (strict_tenant_isolation != 0u) return kGpuSamNoTenantKey;
    return (batch_adapter_epoch == 0u) ? 1u : batch_adapter_epoch;
}

/// Bit layout of 64-bit packed hash-trie bucket entry:
///   [63:32] tag32     (32-bit secondary hash mixing slot_id, epoch, order_idx, and tokens)
///   [31:27] slot_id   (5-bit exact owning slot index 0..23)
///   [26:25] order_idx (2-bit N-gram order index: 0=8g, 1=6g, 2=4g, 3=3g)
///   [24]    valid     (always 1 -> non-zero entry guaranteed; 0ULL == EMPTY)
///   [23:0]  pos24     (24-bit monotonic logical end-position in slot's history)
STRATA_AGX_SAM_HD uint64_t pack_entry64(uint32_t tag32, uint32_t slot_id,
                                        uint32_t order_idx, uint32_t pos24) noexcept {
    return (static_cast<uint64_t>(tag32) << 32) |
           (static_cast<uint64_t>(slot_id & 0x1Fu) << 27) |
           (static_cast<uint64_t>(order_idx & 0x3u) << 25) |
           (1ull << 24) |
           static_cast<uint64_t>(pos24 & 0xFFFFFFu);
}

STRATA_AGX_SAM_HD uint64_t entry_key_bits(uint64_t entry) noexcept { return entry & kGpuSamEntryKeyMask; }
STRATA_AGX_SAM_HD uint32_t entry_pos24(uint64_t entry) noexcept { return static_cast<uint32_t>(entry & 0xFFFFFFu); }
STRATA_AGX_SAM_HD uint32_t entry_slot_id(uint64_t entry) noexcept { return static_cast<uint32_t>((entry >> 27) & 0x1Fu); }
STRATA_AGX_SAM_HD uint32_t entry_order_idx(uint64_t entry) noexcept { return static_cast<uint32_t>((entry >> 25) & 0x3u); }
STRATA_AGX_SAM_HD uint32_t entry_tag32(uint64_t entry) noexcept { return static_cast<uint32_t>(entry >> 32); }

/// Hash an N-gram ending at `end_pos` (reading newest-to-oldest tokens `[end_pos .. end_pos - ord + 1]`)
/// from a 24-bit ring with explicit power-of-two `ring_mask`. Returns false if any token is `< 0`.
STRATA_AGX_SAM_HD bool hash_ngram_ring_masked(const uint8_t* slot_ring, uint32_t end_pos,
                                              int ord, uint32_t ring_mask, uint32_t slot_id,
                                              uint32_t epoch, uint32_t order_idx,
                                              uint32_t& out_set, uint32_t& out_tag32,
                                              uint32_t& out_way_hint) noexcept {
    uint64_t acc = 0xcbf29ce484222325ull;
    for (int j = 0; j < ord; ++j) {
        const int32_t t = load_tok24(slot_ring, (end_pos - static_cast<uint32_t>(j)) & ring_mask);
        if (t < 0) return false;
        acc = hash_step(acc, static_cast<uint32_t>(t));
    }
    const uint64_t h = hash_finalize(acc, slot_id, epoch, order_idx);
    out_set      = static_cast<uint32_t>(h & kGpuSamSetMask);
    out_tag32    = static_cast<uint32_t>(h >> 32);
    out_way_hint = static_cast<uint32_t>((h >> 18) & 3u);
    return true;
}

STRATA_AGX_SAM_HD bool hash_ngram_ring(const uint8_t* slot_ring, uint32_t end_pos,
                                       int ord, uint32_t slot_id, uint32_t epoch, uint32_t order_idx,
                                       uint32_t& out_set, uint32_t& out_tag32, uint32_t& out_way_hint) noexcept {
    return hash_ngram_ring_masked(slot_ring, end_pos, ord, kGpuSamRingMask, slot_id, epoch, order_idx,
                                  out_set, out_tag32, out_way_hint);
}

/// Pure register-only 4-way set-associative slot selector (0 dynamic local arrays -> 0 STACK spills):
///   - Allows up to 2 distinct recent occurrences of the same key when empty ways exist (improves LCS).
///   - Never lets a repeated key evict unrelated keys in a full set (overwrites its own existing way).
///   - Breaks ties deterministically via `start_way`.
STRATA_AGX_SAM_HD uint32_t select_insert_way(uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3,
                                             uint64_t want_key, uint32_t start_way) noexcept {
    const bool m0 = (entry_key_bits(w0) == want_key);
    const bool m1 = (entry_key_bits(w1) == want_key);
    const bool m2 = (entry_key_bits(w2) == want_key);
    const bool m3 = (entry_key_bits(w3) == want_key);
    const uint32_t n_match = static_cast<uint32_t>(m0) + static_cast<uint32_t>(m1) +
                             static_cast<uint32_t>(m2) + static_cast<uint32_t>(m3);

    const bool e0 = (w0 == 0ull);
    const bool e1 = (w1 == 0ull);
    const bool e2 = (w2 == 0ull);
    const bool e3 = (w3 == 0ull);
    const bool any_empty = (e0 || e1 || e2 || e3);

    if (n_match >= 2u) {
        uint32_t best_w = 0u;
        uint32_t min_pos = 0xFFFFFFFFu;
        if (m0 && entry_pos24(w0) < min_pos) { min_pos = entry_pos24(w0); best_w = 0u; }
        if (m1 && entry_pos24(w1) < min_pos) { min_pos = entry_pos24(w1); best_w = 1u; }
        if (m2 && entry_pos24(w2) < min_pos) { min_pos = entry_pos24(w2); best_w = 2u; }
        if (m3 && entry_pos24(w3) < min_pos) { min_pos = entry_pos24(w3); best_w = 3u; }
        return best_w;
    }
    if (n_match == 1u && !any_empty) {
        if (m0) return 0u;
        if (m1) return 1u;
        if (m2) return 2u;
        return 3u;
    }
    if (any_empty) {
        const uint32_t s0 = start_way & 3u;
        const uint32_t s1 = (s0 + 1u) & 3u;
        const uint32_t s2 = (s0 + 2u) & 3u;
        const uint32_t s3 = (s0 + 3u) & 3u;
        auto is_e = [&](uint32_t idx) noexcept -> bool {
            return (idx == 0u) ? e0 : ((idx == 1u) ? e1 : ((idx == 2u) ? e2 : e3));
        };
        if (is_e(s0)) return s0;
        if (is_e(s1)) return s1;
        if (is_e(s2)) return s2;
        return s3;
    }
    return start_way & 3u;
}

/// Total ordering score for candidate matches (packed into one 64-bit unsigned word):
///   bit  38    : confident flag (lcs >= min_lcs_conf && avail_cont >= min_drafts_conf)
///   bits 37:32 : exact LCS length (0..32)
///   bits 31:24 : capped continuation count min(avail_cont, k_draft) (0..12)
///   bits 23:0  : logical end_pos (most recent wins ties)
STRATA_AGX_SAM_HD uint64_t rank_candidate_score(int lcs, uint32_t avail_cont, int k_draft,
                                                int min_lcs_conf, int min_drafts_conf,
                                                uint32_t pos24) noexcept {
    if (lcs <= 0 || avail_cont == 0u || k_draft <= 0) return 0ull;
    const uint32_t c_cont = (avail_cont < static_cast<uint32_t>(k_draft))
                                ? avail_cont
                                : static_cast<uint32_t>(k_draft);
    const uint64_t conf = (lcs >= min_lcs_conf && static_cast<int>(c_cont) >= min_drafts_conf) ? 1ull : 0ull;
    const uint64_t u_lcs = static_cast<uint64_t>(lcs & 0x3F);
    return (conf << 38) | (u_lcs << 32) | (static_cast<uint64_t>(c_cont & 0xFFu) << 24) |
           static_cast<uint64_t>(pos24 & 0xFFFFFFu);
}

STRATA_AGX_SAM_HD bool score_is_confident(uint64_t score) noexcept { return ((score >> 38) & 1ull) != 0ull; }
STRATA_AGX_SAM_HD int  score_lcs(uint64_t score) noexcept { return static_cast<int>((score >> 32) & 0x3Full); }
STRATA_AGX_SAM_HD uint32_t score_pos24(uint64_t score) noexcept { return static_cast<uint32_t>(score & 0xFFFFFFu); }

}  // namespace gpu_sam

// =================================================================================================
// 4. Opt-In Flag Query & CUDA Launch / Device Pool API
// =================================================================================================

namespace detail {
inline std::atomic<int>& shared_swarm_sam_flag_cache_agx() noexcept {
    static std::atomic<int> state{-1};
    return state;
}
}  // namespace detail

/// Opt-in Tenant-Scoped Shared Swarm SAM (`STRATA_SHARED_SWARM_SAM=1`, default=0; read directly via
/// `std::getenv` without bloating `env.hpp`). Activates dedicated `slot_id=31` per-tenant key scoping
/// with fail-closed zero cross-tenant bleed and lossless `KL=0.0` parity (`<think>` early-exit OFF).
inline bool shared_swarm_sam_enabled_agx() noexcept {
    int s = detail::shared_swarm_sam_flag_cache_agx().load(std::memory_order_acquire);
    if (s < 0) {
        const char* v = std::getenv("STRATA_SHARED_SWARM_SAM");
        s = (v != nullptr && v[0] != '\0' && v[0] != '0') ? 1 : 0;
        detail::shared_swarm_sam_flag_cache_agx().store(s, std::memory_order_release);
    }
    return s != 0;
}

inline void shared_swarm_sam_reset_for_tests_agx() noexcept {
    detail::shared_swarm_sam_flag_cache_agx().store(-1, std::memory_order_release);
}

/// Deterministic 32-bit non-zero tenant key derivation (FNV-1a + SplitMix64) from a workspace/tenant ID
/// and LoRA adapter epoch. Empty/null tenant IDs return `kGpuSamNoTenantKey` (0u, fail-closed).
inline uint32_t gpu_sam_derive_tenant_key(const char* tenant_id, size_t len,
                                          uint32_t adapter_epoch) noexcept {
    if (tenant_id == nullptr || len == 0u) return kGpuSamNoTenantKey;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(tenant_id[i]));
        h *= 0x100000001b3ull;
    }
    const uint32_t ep = (adapter_epoch == 0u) ? 1u : adapter_epoch;
    h = gpu_sam::splitmix64(h ^ (static_cast<uint64_t>(ep) * 0x9e3779b97f4a7c15ull));
    const uint32_t key = static_cast<uint32_t>((h ^ (h >> 32)) & 0xFFFFFFFFu);
    return (key == kGpuSamNoTenantKey) ? 1u : key;
}

inline uint32_t gpu_sam_derive_tenant_key(std::string_view tenant_id,
                                          uint32_t adapter_epoch = 1u) noexcept {
    return gpu_sam_derive_tenant_key(tenant_id.data(), tenant_id.size(), adapter_epoch);
}

inline bool gpu_sam_trie_enabled_agx() noexcept { return env().gpu_sam_trie || shared_swarm_sam_enabled_agx(); }
inline bool gpu_sam_arctic_shared_enabled_agx() noexcept {
    return env().gpu_sam_arctic_shared || shared_swarm_sam_enabled_agx();
}
inline bool mtp_sam_direct_handoff_enabled_agx() noexcept { return env().mtp_sam_direct_handoff; }

namespace cuda {

/// CUDA-Graph-capturable O(1) epoch-bump reset/abort of one or more slots (0 cudaMemset, 0 host sync).
bool gpu_sam_reset_slots_agx(const GpuSamTrieDevView& view, const GpuSamResetBatch& batch, void* stream) noexcept;

/// O(1) Arctic shared corpus epoch reset (advances `valid_min_pos` & `adapter_epoch` without clearing 8 MiB table).
bool gpu_sam_reset_shared_agx(const GpuSamTrieDevView& view, uint32_t new_adapter_epoch, void* stream) noexcept;

/// Parallel bulk prompt ingest for a single slot (`d_toks[0..n_toks-1]` on GPU, lock-free atomic pack).
/// When `arctic_shared` is true and `view.shared_active != 0`, also populates the shared 1M cross-agent ring
/// tagged with `adapter_epoch` (or skips shared ingest fail-closed if `strict_tenant && adapter_epoch == 0`).
bool gpu_sam_ingest_prompt_agx(const GpuSamTrieDevView& view, uint32_t slot_id,
                               const int32_t* d_toks, uint32_t n_toks, void* stream,
                               bool arctic_shared = false, uint32_t adapter_epoch = 1u,
                               bool strict_tenant = false) noexcept;

/// CUDA-Graph-capturable 0-CPU-sync incremental ingest of accepted tokens `[0..n_acc-1]` from GPU
/// verdict buffers directly into per-slot rings (+ Arctic 1M shared ring when `batch.arctic_shared=1`).
bool gpu_sam_ingest_accepted_agx(const GpuSamTrieDevView& view, const GpuSamIngestBatch& batch, void* stream) noexcept;

/// CUDA-Graph-capturable 0-CPU-sync longest-match-first (8 -> 6 -> 4 -> 3) GPU lookup writing
/// `k_draft` lookahead token IDs + `matched_flag` straight into the verify input token buffer and
/// computing atomic-free full-group `all_matched` for blk.40 MTP skip.
bool gpu_sam_lookup_drafts_agx(const GpuSamTrieDevView& view, const GpuSamLookupBatch& batch, void* stream) noexcept;

/// Reusable CUDA 12.4+ CU_GRAPH_COND_TYPE_IF conditional graph handle pairing GPU SAM lookup
/// directly with a conditionally skipped blk.40 body graph (need_blk40 = !all_matched, 0 host sync).
struct GpuSamCondMtpGraph {
    void*              root_graph  = nullptr;
    void*              exec        = nullptr;
    unsigned long long cond_handle = 0ull;
    int                device      = -1;

    bool valid() const noexcept { return exec != nullptr; }
};

/// Returns true on native CUDA 12.4+ builds supporting CU_GRAPH_COND_TYPE_IF device conditionals.
bool gpu_sam_cond_graph_supported_agx() noexcept;

/// Build ONE reusable CUDA 12.4+ CU_GRAPH_COND_TYPE_IF graph:
///   Node 1: optional `capture_prefix_fn` (e.g. unconditional committed blk.40 KV catch-up)
///           + `gpu_sam_lookup_drafts_indirect_cond_agx_kernel(view, d_batch, cond_handle)` reading
///           mapped `d_batch` via coherent `ld.global.cv` and setting `need_blk40 = (all_matched == 0) ? 1 : 0`
///           directly on GPU via `cudaGraphSetConditional`.
///   Node 2: `cudaGraphNodeTypeConditional` (`cudaGraphCondTypeIf`) executing `capture_blk40_fn(body_stream)`
///           ONLY when `need_blk40 != 0` (ZERO host sync, ZERO graph re-instantiation across rounds!).
bool gpu_sam_build_cond_mtp_graph_agx(int device,
                                      const GpuSamTrieDevView& view,
                                      GpuSamLookupBatch* d_batch,
                                      int max_slots,
                                      const std::function<bool(void* body_stream)>& capture_blk40_fn,
                                      void* capture_stream,
                                      GpuSamCondMtpGraph& out_graph,
                                      std::string& err,
                                      const std::function<bool(void* prefix_stream)>& capture_prefix_fn = {}) noexcept;

bool gpu_sam_launch_cond_mtp_graph_agx(const GpuSamCondMtpGraph& graph, void* stream) noexcept;
void gpu_sam_destroy_cond_mtp_graph_agx(GpuSamCondMtpGraph& graph) noexcept;

/// RAII GPU VRAM owner for the strictly bounded 26.003 MiB (< 28 MiB <= 32 MiB) 24-slot arena.
/// Allocates once outside CUDA Graph capture; Anti-Xid teardown syncs owning device before cudaFree.
class GpuSamTrieDevicePool {
public:
    GpuSamTrieDevicePool() = default;
    ~GpuSamTrieDevicePool();
    GpuSamTrieDevicePool(const GpuSamTrieDevicePool&) = delete;
    GpuSamTrieDevicePool& operator=(const GpuSamTrieDevicePool&) = delete;

    /// Allocate and zero-initialize the 26.003 MiB arena on `device` (strictly outside graph capture).
    /// When `arctic_shared` is true, activates the 0-extra-VRAM Dual-Tree partition inside the 18 MiB ring.
    bool init(int device, void* stream = nullptr, bool arctic_shared = false) noexcept;
    void destroy() noexcept;

    bool initialized() const noexcept { return initialized_; }
    bool arctic_shared_active() const noexcept { return initialized_ && view_.shared_active != 0u; }
    int  device() const noexcept { return device_; }
    static constexpr uint64_t vram_bytes() noexcept { return kGpuSamTotalVramBytes; }
    const GpuSamTrieDevView& view() const noexcept { return view_; }

private:
    bool              initialized_ = false;
    int               device_      = -1;
    GpuSamTrieDevView view_{};
};

}  // namespace cuda

// =================================================================================================
// 5. Bit-Exact Host Reference Simulator (Exact Same Hash / Pack / Ring / Lookup Algorithm as CUDA)
// =================================================================================================

class GpuSamTrieHostRef {
public:
    explicit GpuSamTrieHostRef(bool arctic_shared = false)
        : ring_(kGpuSamRingTotalBytes, 0u),
          table_(kGpuSamTableEntries, 0ull),
          meta_(kGpuSamMaxSlots),
          out_(kGpuSamMaxSlots),
          arctic_shared_(arctic_shared) {
        reset_all();
    }

    static constexpr uint64_t vram_bytes() noexcept { return kGpuSamTotalVramBytes; }
    bool arctic_shared_active() const noexcept { return arctic_shared_; }
    void set_arctic_shared(bool on) noexcept {
        arctic_shared_ = on;
        reset_all();
    }

    void reset_all() noexcept {
        std::fill(ring_.begin(), ring_.end(), static_cast<uint8_t>(0u));
        std::fill(table_.begin(), table_.end(), 0ull);
        for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
            meta_[s] = GpuSamSlotMeta{};
            meta_[s].epoch = 1u;
            meta_[s].last_match_pos = kGpuSamInvalidPos;
            out_[s] = GpuSamLookupResult{};
            for (int k = 0; k < kGpuSamMaxDrafts; ++k) out_[s].draft_toks[k] = -1;
            out_[s].match_pos = kGpuSamInvalidPos;
        }
        group_flag_ = GpuSamGroupFlag{};
        if (arctic_shared_) {
            GpuSamSharedMeta* sm = shared_meta_mut();
            *sm = GpuSamSharedMeta{};
            sm->adapter_epoch = 1u;
            sm->active = 1u;
        }
    }

    void reset_shared(uint32_t new_adapter_epoch) noexcept {
        if (!arctic_shared_) return;
        GpuSamSharedMeta* sm = shared_meta_mut();
        sm->valid_min_pos = sm->total_len;
        sm->adapter_epoch = (new_adapter_epoch == 0u) ? 1u : new_adapter_epoch;
    }

    /// O(1) slot reset / abort: bumps slot epoch + clears slot metadata ONLY (never touches 8 MiB table
    /// or other 23 concurrent slots!).
    void reset_slot(uint32_t slot_id) noexcept {
        if (slot_id >= kGpuSamMaxSlots) return;
        GpuSamSlotMeta& m = meta_[slot_id];
        m.total_len = 0u;
        m.epoch = (m.epoch + 1u == 0u) ? 1u : (m.epoch + 1u);
        m.last_match_pos = kGpuSamInvalidPos;
        m.last_match_len_at = 0u;
        m.last_lcs = 0u;
        m.active = 0u;
        GpuSamLookupResult& r = out_[slot_id];
        for (int k = 0; k < kGpuSamMaxDrafts; ++k) r.draft_toks[k] = -1;
        r.n_drafts = 0;
        r.lcs_len = 0;
        r.matched_flag = 0u;
        r.match_pos = kGpuSamInvalidPos;
    }

    void reset_slots(const GpuSamResetBatch& batch) noexcept {
        const int n = std::min<int>(std::max<int>(0, batch.n_slots), static_cast<int>(kGpuSamMaxSlots));
        for (int i = 0; i < n; ++i) reset_slot(batch.slot_ids[i]);
    }

    /// Ingest a prompt of `n_toks` tokens into `slot_id` (and optionally into Arctic shared 1M corpus).
    /// When `strict_tenant` is true and `adapter_epoch == 0u`, shared ingest is fail-closed skipped.
    void ingest_prompt(uint32_t slot_id, const int32_t* toks, uint32_t n_toks,
                       bool also_shared = false, uint32_t adapter_epoch = 1u,
                       bool strict_tenant = false) noexcept {
        if (slot_id >= kGpuSamMaxSlots || toks == nullptr || n_toks == 0u) return;
        const uint32_t lcap = local_ring_cap();
        const uint32_t lmask = local_ring_mask();
        GpuSamSlotMeta& m = meta_[slot_id];
        if (m.total_len + n_toks >= kGpuSamMaxPos24) reset_slot(slot_id);
        uint8_t* slot_ring = local_ring_mut(slot_id);
        const uint32_t old_len = m.total_len;
        for (uint32_t i = 0; i < n_toks; ++i) {
            gpu_sam::store_tok24(slot_ring, (old_len + i) & lmask, toks[i]);
        }
        const uint32_t new_len = old_len + n_toks;
        const uint32_t ring_min = (new_len > lcap) ? (new_len - lcap) : 0u;
        const uint32_t pos_begin = std::max<uint32_t>(ring_min, (old_len > 0u) ? (old_len - 1u) : 0u);
        const uint32_t pos_end = (new_len > 0u) ? (new_len - 1u) : 0u;
        for (uint32_t pos = pos_begin; pos < pos_end; ++pos) {
            insert_pos_all_orders(slot_ring, lmask, slot_id, m.epoch, ring_min, pos);
        }
        m.total_len = new_len;
        m.active = 1u;

        if (arctic_shared_ && also_shared) {
            const uint32_t eff_ep = gpu_sam::resolve_shared_tenant_key(
                strict_tenant ? adapter_epoch : kGpuSamNoTenantKey,
                adapter_epoch,
                strict_tenant ? 1u : 0u);
            if (eff_ep != kGpuSamNoTenantKey) {
                ingest_shared_slice(nullptr, 0u, toks, n_toks, eff_ep, strict_tenant);
            }
        }
    }

    /// Bit-exact host mirror of `gpu_sam_ingest_accepted_agx_kernel`.
    void ingest_accepted(const GpuSamIngestBatch& batch) noexcept {
        const int n = std::min<int>(std::max<int>(0, batch.n_slots), static_cast<int>(kGpuSamMaxSlots));
        const uint32_t lcap = local_ring_cap();
        const uint32_t lmask = local_ring_mask();
        for (int bi = 0; bi < n; ++bi) {
            const uint32_t slot_id = batch.slot_ids[bi];
            if (slot_id >= kGpuSamMaxSlots || batch.verdict_toks[bi] == nullptr) continue;
            const int32_t raw_n = (batch.n_acc_dev[bi] != nullptr) ? *batch.n_acc_dev[bi] : batch.fixed_n_acc[bi];
            const int32_t cap = std::min<int32_t>(
                (batch.max_n_acc[bi] > 0) ? batch.max_n_acc[bi] : kGpuSamMaxIngestStep,
                kGpuSamMaxIngestStep);
            const int32_t n_acc = std::max<int32_t>(0, std::min<int32_t>(raw_n, cap));
            if (n_acc <= 0) continue;

            GpuSamSlotMeta& m = meta_[slot_id];
            if (m.total_len + static_cast<uint32_t>(n_acc) >= kGpuSamMaxPos24) reset_slot(slot_id);
            uint8_t* slot_ring = local_ring_mut(slot_id);
            const uint32_t old_len = m.total_len;
            const uint32_t old_min = (old_len > lcap) ? (old_len - lcap) : 0u;
            const uint32_t pfx_len = std::min<uint32_t>(kGpuSamArcticMaxPrefix, old_len - old_min);
            int32_t pfx_toks[kGpuSamArcticMaxPrefix]{};
            for (uint32_t k = 0; k < pfx_len; ++k) {
                pfx_toks[k] = gpu_sam::load_tok24(slot_ring, (old_len - pfx_len + k) & lmask);
            }

            for (int32_t i = 0; i < n_acc; ++i) {
                gpu_sam::store_tok24(slot_ring, (old_len + static_cast<uint32_t>(i)) & lmask,
                                     batch.verdict_toks[bi][i]);
            }
            const uint32_t new_len = old_len + static_cast<uint32_t>(n_acc);
            const uint32_t ring_min = (new_len > lcap) ? (new_len - lcap) : 0u;
            const uint32_t pos_begin = std::max<uint32_t>(ring_min, (old_len > 0u) ? (old_len - 1u) : 0u);
            const uint32_t pos_end = (new_len > 0u) ? (new_len - 1u) : 0u;
            for (uint32_t pos = pos_begin; pos < pos_end; ++pos) {
                insert_pos_all_orders(slot_ring, lmask, slot_id, m.epoch, ring_min, pos);
            }
            m.total_len = new_len;
            m.active = 1u;

            if (arctic_shared_ && batch.arctic_shared != 0u) {
                const uint32_t slot_ep = gpu_sam::resolve_shared_tenant_key(
                    batch.tenant_keys[bi], batch.adapter_epoch, batch.strict_tenant_isolation);
                if (slot_ep != kGpuSamNoTenantKey) {
                    ingest_shared_slice(pfx_toks, pfx_len, batch.verdict_toks[bi],
                                        static_cast<uint32_t>(n_acc), slot_ep,
                                        batch.strict_tenant_isolation != 0u);
                }
            }
        }
    }

    /// Bit-exact host mirror of `gpu_sam_lookup_drafts_agx_kernel` (including tenant-scoped shared fallback).
    void lookup_drafts(const GpuSamLookupBatch& batch) noexcept {
        const int n = std::min<int>(std::max<int>(0, batch.n_slots), static_cast<int>(kGpuSamMaxSlots));
        const int min_match = std::clamp(batch.min_match, 3, 8);
        const uint32_t lcap = local_ring_cap();
        const uint32_t lmask = local_ring_mask();
        uint32_t matched_cnt = 0u;

        for (int bi = 0; bi < n; ++bi) {
            const uint32_t ad_ep = gpu_sam::resolve_shared_tenant_key(
                batch.tenant_keys[bi], batch.adapter_epoch, batch.strict_tenant_isolation);
            const uint32_t slot_id = batch.slot_ids[bi];
            if (slot_id >= kGpuSamMaxSlots) {
                if (batch.verify_matched_dst != nullptr) batch.verify_matched_dst[bi] = 0u;
                if (batch.verify_ndrafts_dst != nullptr) batch.verify_ndrafts_dst[bi] = 0;
                continue;
            }
            GpuSamSlotMeta& m = meta_[slot_id];
            GpuSamLookupResult& res = out_[slot_id];
            const uint8_t* slot_ring = local_ring_ptr(slot_id);
            const uint32_t total_len = m.total_len;
            const uint32_t ring_min = (total_len > lcap) ? (total_len - lcap) : 0u;
            const uint32_t avail_tail = std::min<uint32_t>(total_len - ring_min, static_cast<uint32_t>(kGpuSamMaxLcs));
            const int k_draft = std::clamp(batch.k_draft[bi], 0, kGpuSamMaxDrafts);

            int32_t tail[kGpuSamMaxLcs];
            for (uint32_t j = 0; j < static_cast<uint32_t>(kGpuSamMaxLcs); ++j) {
                tail[j] = (j < avail_tail)
                              ? gpu_sam::load_tok24(slot_ring, (total_len - 1u - j) & lmask)
                              : -1;
            }

            uint64_t best_score = 0ull;
            bool use_shared = false;
            const bool can_probe_shared =
                (avail_tail >= static_cast<uint32_t>(min_match)) && (k_draft > 0) && (tail[0] >= 0);

            if (total_len >= static_cast<uint32_t>(min_match + 1) && can_probe_shared) {
                auto eval_cand = [&](uint32_t cand_pos, int req_ord) noexcept -> uint64_t {
                    if (cand_pos == kGpuSamInvalidPos) return 0ull;
                    if (cand_pos < ring_min + static_cast<uint32_t>(req_ord - 1)) return 0ull;
                    if (cand_pos + 1u >= total_len) return 0ull;
                    const uint32_t max_back = std::min<uint32_t>(avail_tail, cand_pos - ring_min + 1u);
                    int lcs = 0;
                    while (static_cast<uint32_t>(lcs) < max_back) {
                        const int32_t rt = gpu_sam::load_tok24(
                            slot_ring, (cand_pos - static_cast<uint32_t>(lcs)) & lmask);
                        if (rt != tail[lcs]) break;
                        ++lcs;
                    }
                    if (lcs < req_ord) return 0ull;
                    const uint32_t avail_cont = total_len - 1u - cand_pos;
                    return gpu_sam::rank_candidate_score(
                        lcs, avail_cont, k_draft,
                        batch.min_lcs_confident, batch.min_drafts_confident, cand_pos);
                };

                // Stage 1: Sequential cursor hint (0 hash-table lookups on sustained code/JSON copies)
                if (m.last_match_pos != kGpuSamInvalidPos && total_len >= m.last_match_len_at) {
                    const uint32_t delta = total_len - m.last_match_len_at;
                    const uint32_t c0 = m.last_match_pos + delta;
                    const uint32_t c1 = c0 + 1u;
                    const uint32_t c2 = (c0 > 0u) ? (c0 - 1u) : kGpuSamInvalidPos;
                    best_score = std::max(best_score, eval_cand(c0, min_match));
                    best_score = std::max(best_score, eval_cand(c1, min_match));
                    best_score = std::max(best_score, eval_cand(c2, min_match));
                }

                // Stage 2: Longest-match-first (8 -> 6 -> 4 -> 3) 4-way local hash-trie probe
                const bool cursor_strong =
                    gpu_sam::score_is_confident(best_score) &&
                    (gpu_sam::score_lcs(best_score) >= 16 ||
                     (gpu_sam::score_lcs(best_score) >= 8 &&
                      static_cast<uint32_t>(gpu_sam::score_lcs(best_score)) == avail_tail));

                if (!cursor_strong) {
                    uint64_t acc = 0xcbf29ce484222325ull;
                    uint64_t h_ord[kGpuSamNumOrders] = {0ull, 0ull, 0ull, 0ull};
                    bool     ok_ord[kGpuSamNumOrders] = {false, false, false, false};
                    for (int j = 0; j < 8; ++j) {
                        if (static_cast<uint32_t>(j) >= avail_tail || tail[j] < 0) break;
                        acc = gpu_sam::hash_step(acc, static_cast<uint32_t>(tail[j]));
                        if (j == 2) { h_ord[3] = gpu_sam::hash_finalize(acc, slot_id, m.epoch, 3u); ok_ord[3] = true; }
                        if (j == 3) { h_ord[2] = gpu_sam::hash_finalize(acc, slot_id, m.epoch, 2u); ok_ord[2] = true; }
                        if (j == 5) { h_ord[1] = gpu_sam::hash_finalize(acc, slot_id, m.epoch, 1u); ok_ord[1] = true; }
                        if (j == 7) { h_ord[0] = gpu_sam::hash_finalize(acc, slot_id, m.epoch, 0u); ok_ord[0] = true; }
                    }

                    for (int o = 0; o < kGpuSamNumOrders; ++o) {
                        const int ord = gpu_sam::order_len(o);
                        if (ord < min_match) break;
                        if (!ok_ord[o]) continue;
                        if (gpu_sam::score_is_confident(best_score) && gpu_sam::score_lcs(best_score) >= ord) break;

                        const uint32_t set_idx = static_cast<uint32_t>(h_ord[o] & kGpuSamSetMask);
                        const uint32_t tag32   = static_cast<uint32_t>(h_ord[o] >> 32);
                        const uint64_t want_key = gpu_sam::pack_entry64(tag32, slot_id, static_cast<uint32_t>(o), 0u);
                        const uint64_t* set_ptr = table_.data() + (static_cast<size_t>(set_idx) << 2);
                        for (uint32_t w = 0; w < kGpuSamNumWays; ++w) {
                            const uint64_t e = set_ptr[w];
                            if (gpu_sam::entry_key_bits(e) != want_key) continue;
                            best_score = std::max(best_score, eval_cand(gpu_sam::entry_pos24(e), ord));
                        }
                    }
                }
            }

            // Stage 2b: Tenant-Scoped Arctic Dual-Tree shared cross-agent fallback (local checked first ->
            // shared accepted ONLY when ad_ep != 0 && shared_lcs >= max(6, local_lcs + 1) AND per-token
            // tenant/adapter_epoch matches!).
            if (arctic_shared_ && batch.arctic_shared != 0u && can_probe_shared && ad_ep != kGpuSamNoTenantKey) {
                const GpuSamSharedMeta& sm = *shared_meta_ptr();
                const uint32_t sh_total = sm.total_len;
                const uint32_t sh_ring_min = (sh_total > kGpuSamArcticSharedCap)
                                                 ? (sh_total - kGpuSamArcticSharedCap)
                                                 : 0u;
                const uint32_t sh_min = std::max(sh_ring_min, sm.valid_min_pos);
                const int local_lcs = (best_score > 0ull) ? gpu_sam::score_lcs(best_score) : 0;
                const int req_sh_lcs = std::max(6, local_lcs + 1);

                if (sh_total > sh_min + static_cast<uint32_t>(min_match) &&
                    static_cast<int>(avail_tail) >= req_sh_lcs) {
                    const uint8_t* sh_ring = shared_ring_ptr();
                    const uint32_t* sh_ep = shared_epoch_ptr();

                    auto eval_shared_cand = [&](uint32_t cand_pos, int req_ord) noexcept -> uint64_t {
                        if (cand_pos == kGpuSamInvalidPos) return 0ull;
                        if (cand_pos < sh_min + static_cast<uint32_t>(req_ord - 1)) return 0ull;
                        if (cand_pos + 1u >= sh_total) return 0ull;
                        const uint32_t max_back = std::min<uint32_t>(avail_tail, cand_pos - sh_min + 1u);
                        int lcs = 0;
                        while (static_cast<uint32_t>(lcs) < max_back) {
                            const uint32_t rp = (cand_pos - static_cast<uint32_t>(lcs)) & kGpuSamArcticSharedMask;
                            if (sh_ep[rp] != ad_ep) break;
                            const int32_t rt = gpu_sam::load_tok24(sh_ring, rp);
                            if (rt != tail[lcs]) break;
                            ++lcs;
                        }
                        if (lcs < req_ord || lcs < req_sh_lcs) return 0ull;
                        const uint32_t raw_cont = std::min<uint32_t>(static_cast<uint32_t>(k_draft), sh_total - 1u - cand_pos);
                        uint32_t valid_cont = 0u;
                        for (uint32_t c = 0u; c < raw_cont; ++c) {
                            const uint32_t cp = (cand_pos + 1u + c) & kGpuSamArcticSharedMask;
                            if (sh_ep[cp] != ad_ep) break;
                            if (gpu_sam::load_tok24(sh_ring, cp) < 0) break;
                            ++valid_cont;
                        }
                        if (valid_cont == 0u) return 0ull;
                        return gpu_sam::rank_candidate_score(
                            lcs, valid_cont, k_draft,
                            std::max(batch.min_lcs_confident, req_sh_lcs),
                            batch.min_drafts_confident, cand_pos);
                    };

                    uint64_t acc = 0xcbf29ce484222325ull;
                    uint64_t h_ord[kGpuSamNumOrders] = {0ull, 0ull, 0ull, 0ull};
                    bool     ok_ord[kGpuSamNumOrders] = {false, false, false, false};
                    for (int j = 0; j < 8; ++j) {
                        if (static_cast<uint32_t>(j) >= avail_tail || tail[j] < 0) break;
                        acc = gpu_sam::hash_step(acc, static_cast<uint32_t>(tail[j]));
                        if (j == 2) { h_ord[3] = gpu_sam::hash_finalize(acc, kGpuSamSharedSlotId, ad_ep, 3u); ok_ord[3] = true; }
                        if (j == 3) { h_ord[2] = gpu_sam::hash_finalize(acc, kGpuSamSharedSlotId, ad_ep, 2u); ok_ord[2] = true; }
                        if (j == 5) { h_ord[1] = gpu_sam::hash_finalize(acc, kGpuSamSharedSlotId, ad_ep, 1u); ok_ord[1] = true; }
                        if (j == 7) { h_ord[0] = gpu_sam::hash_finalize(acc, kGpuSamSharedSlotId, ad_ep, 0u); ok_ord[0] = true; }
                    }

                    uint64_t sh_best = 0ull;
                    for (int o = 0; o < kGpuSamNumOrders; ++o) {
                        const int ord = gpu_sam::order_len(o);
                        if (ord < min_match) break;
                        if (!ok_ord[o]) continue;
                        if (gpu_sam::score_is_confident(sh_best) && gpu_sam::score_lcs(sh_best) >= ord) break;

                        const uint32_t set_idx = static_cast<uint32_t>(h_ord[o] & kGpuSamSetMask);
                        const uint32_t tag32   = static_cast<uint32_t>(h_ord[o] >> 32);
                        const uint64_t want_key = gpu_sam::pack_entry64(tag32, kGpuSamSharedSlotId, static_cast<uint32_t>(o), 0u);
                        const uint64_t* set_ptr = table_.data() + (static_cast<size_t>(set_idx) << 2);
                        for (uint32_t w = 0; w < kGpuSamNumWays; ++w) {
                            const uint64_t e = set_ptr[w];
                            if (gpu_sam::entry_key_bits(e) != want_key) continue;
                            sh_best = std::max(sh_best, eval_shared_cand(gpu_sam::entry_pos24(e), ord));
                        }
                    }
                    if (sh_best > best_score && gpu_sam::score_lcs(sh_best) >= req_sh_lcs) {
                        best_score = sh_best;
                        use_shared = true;
                    }
                }
            }

            // Stage 3: Emit lookahead drafts + matched_flag directly into result & verify input buffer
            int32_t n_drafts = 0;
            int32_t best_lcs = 0;
            uint32_t matched_flag = 0u;
            uint32_t best_pos = kGpuSamInvalidPos;
            for (int k = 0; k < kGpuSamMaxDrafts; ++k) res.draft_toks[k] = -1;

            if (best_score > 0ull) {
                best_lcs = gpu_sam::score_lcs(best_score);
                best_pos = gpu_sam::score_pos24(best_score);
                if (use_shared) {
                    const uint32_t sh_total = shared_meta_ptr()->total_len;
                    const uint8_t* sh_ring = shared_ring_ptr();
                    const uint32_t* sh_ep = shared_epoch_ptr();
                    const uint32_t raw_nd = std::min<uint32_t>(static_cast<uint32_t>(k_draft), sh_total - 1u - best_pos);
                    for (uint32_t k = 0; k < raw_nd; ++k) {
                        const uint32_t cp = (best_pos + 1u + k) & kGpuSamArcticSharedMask;
                        if (sh_ep[cp] != ad_ep) break;
                        const int32_t dt = gpu_sam::load_tok24(sh_ring, cp);
                        if (dt < 0) break;
                        res.draft_toks[k] = dt;
                        ++n_drafts;
                    }
                } else {
                    const uint32_t raw_nd = std::min<uint32_t>(static_cast<uint32_t>(k_draft), total_len - 1u - best_pos);
                    for (uint32_t k = 0; k < raw_nd; ++k) {
                        const int32_t dt = gpu_sam::load_tok24(slot_ring, (best_pos + 1u + k) & lmask);
                        if (dt < 0) break;
                        res.draft_toks[k] = dt;
                        ++n_drafts;
                    }
                }
                matched_flag = (best_lcs >= batch.min_lcs_confident && n_drafts >= batch.min_drafts_confident) ? 1u : 0u;
            }

            if (batch.verify_tok_dst[bi] != nullptr && n_drafts > 0 &&
                (matched_flag != 0u || batch.only_write_on_confident == 0u)) {
                for (int32_t k = 0; k < n_drafts; ++k) {
                    batch.verify_tok_dst[bi][static_cast<int32_t>(batch.draft_dst_offset) + k] = res.draft_toks[k];
                }
            }
            res.n_drafts = n_drafts;
            res.lcs_len = best_lcs;
            res.matched_flag = matched_flag;
            res.match_pos = best_pos;

            if (!use_shared) {
                m.last_match_pos = (n_drafts > 0) ? best_pos : kGpuSamInvalidPos;
                m.last_match_len_at = total_len;
                m.last_lcs = static_cast<uint32_t>(best_lcs);
            }

            if (batch.verify_matched_dst != nullptr) batch.verify_matched_dst[bi] = matched_flag;
            if (batch.verify_ndrafts_dst != nullptr) batch.verify_ndrafts_dst[bi] = n_drafts;
            matched_cnt += matched_flag;
        }

        const uint32_t all_ok = (n > 0 && matched_cnt == static_cast<uint32_t>(n)) ? 1u : 0u;
        group_flag_.all_matched = all_ok;
        group_flag_.matched_count = matched_cnt;
        group_flag_.active_count = static_cast<uint32_t>(n);
        if (batch.group_all_matched_dst != nullptr) *batch.group_all_matched_dst = all_ok;
    }

    const GpuSamSlotMeta& meta(uint32_t slot_id) const noexcept { return meta_[slot_id]; }
    const GpuSamLookupResult& result(uint32_t slot_id) const noexcept { return out_[slot_id]; }
    const GpuSamGroupFlag& group_flag() const noexcept { return group_flag_; }
    const GpuSamSharedMeta& shared_meta() const noexcept { return *shared_meta_ptr(); }
    const std::vector<uint64_t>& table() const noexcept { return table_; }
    std::vector<uint64_t>& table_mut_for_tests() noexcept { return table_; }
    const std::vector<uint8_t>& ring() const noexcept { return ring_; }

private:
    uint32_t local_ring_cap() const noexcept {
        return arctic_shared_ ? kGpuSamArcticLocalCap : kGpuSamRingCap;
    }
    uint32_t local_ring_mask() const noexcept {
        return arctic_shared_ ? kGpuSamArcticLocalMask : kGpuSamRingMask;
    }
    uint8_t* local_ring_mut(uint32_t slot_id) noexcept {
        const size_t stride = arctic_shared_ ? static_cast<size_t>(kGpuSamArcticLocalBytesPerSlot)
                                             : static_cast<size_t>(kGpuSamRingBytesPerSlot);
        return ring_.data() + static_cast<size_t>(slot_id) * stride;
    }
    const uint8_t* local_ring_ptr(uint32_t slot_id) const noexcept {
        const size_t stride = arctic_shared_ ? static_cast<size_t>(kGpuSamArcticLocalBytesPerSlot)
                                             : static_cast<size_t>(kGpuSamRingBytesPerSlot);
        return ring_.data() + static_cast<size_t>(slot_id) * stride;
    }
    uint8_t* shared_ring_mut() noexcept {
        return ring_.data() + static_cast<size_t>(kGpuSamArcticSharedRingOffset);
    }
    const uint8_t* shared_ring_ptr() const noexcept {
        return ring_.data() + static_cast<size_t>(kGpuSamArcticSharedRingOffset);
    }
    uint32_t* shared_epoch_mut() noexcept {
        return reinterpret_cast<uint32_t*>(ring_.data() + static_cast<size_t>(kGpuSamArcticSharedEpochOffset));
    }
    const uint32_t* shared_epoch_ptr() const noexcept {
        return reinterpret_cast<const uint32_t*>(ring_.data() + static_cast<size_t>(kGpuSamArcticSharedEpochOffset));
    }
    GpuSamSharedMeta* shared_meta_mut() noexcept {
        return reinterpret_cast<GpuSamSharedMeta*>(ring_.data() + static_cast<size_t>(kGpuSamArcticSharedMetaOffset));
    }
    const GpuSamSharedMeta* shared_meta_ptr() const noexcept {
        return reinterpret_cast<const GpuSamSharedMeta*>(ring_.data() + static_cast<size_t>(kGpuSamArcticSharedMetaOffset));
    }

    void ingest_shared_slice(const int32_t* pfx, uint32_t pfx_len,
                             const int32_t* toks, uint32_t n_toks,
                             uint32_t adapter_epoch,
                             bool strict_tenant = false) noexcept {
        if (!arctic_shared_ || toks == nullptr || n_toks == 0u) return;
        const uint32_t sh_max = kGpuSamArcticSharedCap - 1u;
        if (pfx_len == 0u && n_toks > sh_max) {
            toks += (n_toks - sh_max);
            n_toks = sh_max;
        }
        const uint32_t ad_ep = (adapter_epoch == 0u) ? (strict_tenant ? kGpuSamNoTenantKey : 1u) : adapter_epoch;
        if (ad_ep == kGpuSamNoTenantKey) return;
        const uint32_t slice_n = pfx_len + n_toks;
        // Reserve 1 trailing sentinel cell (`tok = -1, epoch = 0`) separating independent slices so
        // backward LCS and forward draft emission NEVER bleed across unrelated agent slices.
        const uint32_t total_claim = slice_n + 1u;
        GpuSamSharedMeta* sm = shared_meta_mut();
        if (sm->total_len + total_claim >= kGpuSamMaxPos24) {
            sm->total_len = 0u;
            sm->valid_min_pos = 0u;
        }
        const uint32_t sh_base = sm->total_len;
        sm->total_len = sh_base + total_claim;
        if (!strict_tenant) sm->adapter_epoch = ad_ep;
        sm->active = 1u;

        uint8_t* sh_ring = shared_ring_mut();
        uint32_t* sh_ep = shared_epoch_mut();
        for (uint32_t i = 0u; i < slice_n; ++i) {
            const int32_t tok = (i < pfx_len) ? pfx[i] : toks[i - pfx_len];
            const uint32_t rp = (sh_base + i) & kGpuSamArcticSharedMask;
            gpu_sam::store_tok24(sh_ring, rp, tok);
            sh_ep[rp] = ad_ep;
        }
        const uint32_t rp_end = (sh_base + slice_n) & kGpuSamArcticSharedMask;
        gpu_sam::store_tok24(sh_ring, rp_end, -1);
        sh_ep[rp_end] = 0u;
        const uint32_t pos_begin = (pfx_len > 0u) ? (sh_base + pfx_len - 1u) : sh_base;
        const uint32_t pos_end = (slice_n > 0u) ? (sh_base + slice_n - 1u) : sh_base;
        for (uint32_t pos = pos_begin; pos < pos_end; ++pos) {
            insert_pos_all_orders(sh_ring, kGpuSamArcticSharedMask, kGpuSamSharedSlotId, ad_ep, sh_base, pos);
        }
    }

    void insert_pos_all_orders(const uint8_t* slot_ring, uint32_t ring_mask, uint32_t slot_id,
                               uint32_t epoch, uint32_t ring_min, uint32_t pos) noexcept {
        uint64_t acc = 0xcbf29ce484222325ull;
        const uint32_t max_back = pos - ring_min + 1u;
        for (int j = 0; j < 8; ++j) {
            if (static_cast<uint32_t>(j) >= max_back) break;
            const int32_t t = gpu_sam::load_tok24(slot_ring, (pos - static_cast<uint32_t>(j)) & ring_mask);
            if (t < 0) break;
            acc = gpu_sam::hash_step(acc, static_cast<uint32_t>(t));
            int o = -1;
            if (j == 2) o = 3;      // 3-gram
            else if (j == 3) o = 2; // 4-gram
            else if (j == 5) o = 1; // 6-gram
            else if (j == 7) o = 0; // 8-gram
            if (o < 0) continue;

            const uint64_t h = gpu_sam::hash_finalize(acc, slot_id, epoch, static_cast<uint32_t>(o));
            const uint32_t set_idx = static_cast<uint32_t>(h & kGpuSamSetMask);
            const uint32_t tag32   = static_cast<uint32_t>(h >> 32);
            const uint32_t start_w = static_cast<uint32_t>(((h >> 18) ^ slot_id ^ pos) & 3u);
            const uint64_t packed  = gpu_sam::pack_entry64(tag32, slot_id, static_cast<uint32_t>(o), pos);
            const uint64_t want_k  = gpu_sam::entry_key_bits(packed);
            uint64_t* set_ptr = table_.data() + (static_cast<size_t>(set_idx) << 2);
            const uint32_t way = gpu_sam::select_insert_way(
                set_ptr[0], set_ptr[1], set_ptr[2], set_ptr[3], want_k, start_w);
            set_ptr[way] = packed;
        }
    }

    std::vector<uint8_t>            ring_;
    std::vector<uint64_t>           table_;
    std::vector<GpuSamSlotMeta>     meta_;
    std::vector<GpuSamLookupResult> out_;
    GpuSamGroupFlag                 group_flag_{};
    bool                            arctic_shared_ = false;
};

}  // namespace strata::agx
