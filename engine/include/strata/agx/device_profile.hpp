#pragma once
// include/strata/agx/device_profile.hpp - Compact (<=64 B) C++17 POD per-GPU hardware profile
// and pure-CPU policy derivation for NVIDIA CUDA GPUs (sm_86 / sm_89 / sm_120 / sm_121).
//
// Design invariants:
//   - Strict C++17 header: ZERO <cuda_runtime.h> and ZERO strata/agx/env.hpp includes.
//   - Exactly one L1D cache line (sizeof(DeviceProfile) == 64, alignof(DeviceProfile) == 64),
//     trivially copyable and standard-layout POD.
//   - Explicit device_id required on every device query (no implicit device_id = -1 default).
//   - Pure CPU policy derivation (derive_device_policy_agx) enables exhaustive pre-silicon
//     property testing without requiring physical GPUs.
//   - Blackwell consumer/workstation SKUs (sm_120 / sm_121) are tagged pre-silicon verified
//     until validated on physical hardware.

#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strata::agx {

inline constexpr int      kDeviceProfileMaxDevices     = 64;
inline constexpr int32_t  kDeviceProfileL2SmallMaxB    = 16 * 1024 * 1024;   // < 16 MiB  -> kSmall
inline constexpr int32_t  kDeviceProfileL2MediumMaxB   = 64 * 1024 * 1024;   // < 64 MiB  -> kMedium
inline constexpr uint64_t kDeviceProfileL2HotMinL2B    = 64ull << 20;        // >= 64 MiB required
inline constexpr uint64_t kDeviceProfileL2HotHardCapB  = 48ull << 20;        // 48.000 MiB hard cap
inline constexpr uint64_t kDeviceProfileL2HotReserveB  = 24ull << 20;        // >= 24 MiB Normal L2
inline constexpr uint64_t kDeviceProfileL2HotAlignB    = 256ull;             // 256 B alignment
inline constexpr uint64_t kDeviceProfileWddmHostRegCap = 64ull << 20;        // Skip >64 MiB WDDM lock
inline constexpr uint32_t kDeviceProfileKqpMinVramMib  = 11264u;             // >= 12 GB cards only
inline constexpr uint64_t kDeviceProfilePleRamMinMib   = 49152ull;           // 48 GiB RAM floor
inline constexpr int32_t  kDeviceProfileBn128MinRows   = 65;                 // Stock exact floor
inline constexpr int32_t  kDeviceProfileTdrSpinMs      = 1200;               // <= 0.60 * 2000 ms TDR
inline constexpr int32_t  kDeviceProfileDefaultSpinMs  = 5000;
inline constexpr int32_t  kDeviceProfileTdrSliceCapMs  = 400;
inline constexpr int32_t  kDeviceProfileTdrSmallSmCap  = 2048;               // Only when tdr && sm < 32
inline constexpr int32_t  kDeviceProfileWorkstealMax   = 1024;
inline constexpr int32_t  kDeviceProfileDriverSmemCarveoutB = 1024;          // +1,024 B/CTA driver SMEM carveout

/// Estimate max resident blocks/SM from SMEM budget accounting for the mandatory +1,024 B/CTA
/// CUDA driver SMEM carveout (prevents mispredicting 2 CTAs/SM for 50,208 B kernels on 100 KiB SMEM).
inline constexpr int32_t estimate_smem_blocks_per_sm_agx(int32_t max_smem_optin_bytes,
                                                         size_t kernel_smem_bytes,
                                                         int32_t max_blocks_per_sm) noexcept {
    if (max_smem_optin_bytes <= 0 || max_blocks_per_sm <= 0) return 0;
    const uint64_t per_cta = static_cast<uint64_t>(kernel_smem_bytes) +
                             static_cast<uint64_t>(kDeviceProfileDriverSmemCarveoutB);
    if (per_cta == 0ull) return max_blocks_per_sm;
    const uint64_t fit = static_cast<uint64_t>(max_smem_optin_bytes) / per_cta;
    return static_cast<int32_t>(fit > static_cast<uint64_t>(max_blocks_per_sm)
                                    ? static_cast<uint64_t>(max_blocks_per_sm)
                                    : fit);
}

enum class L2CacheTier : uint8_t {
    kUnknown = 0,
    kSmall   = 1,  // < 16 MiB (e.g., 4 MiB A4000, 6 MiB RTX 3080/3090)
    kMedium  = 2,  // [16 MiB, 64 MiB) (e.g., 24 MiB GB10, 36 MiB 4070, 48 MiB 4070 TiS / 5070 Ti)
    kLarge   = 3,  // >= 64 MiB (e.g., 64 MiB 4080/5080, 72 MiB 4090, 96 MiB 5090, 128 MiB PRO 6000)
};

// DeviceProfile::flags bitmask constants.
inline constexpr uint8_t kFlagIsCuda            = static_cast<uint8_t>(1u << 0);
inline constexpr uint8_t kFlagIsWddm            = static_cast<uint8_t>(1u << 1);
inline constexpr uint8_t kFlagTdrWatchdog       = static_cast<uint8_t>(1u << 2);
inline constexpr uint8_t kFlagSupportsL2Persist = static_cast<uint8_t>(1u << 3);
inline constexpr uint8_t kFlagHasFp8TensorCore  = static_cast<uint8_t>(1u << 4);
inline constexpr uint8_t kFlagHasFp4Mma         = static_cast<uint8_t>(1u << 5);
inline constexpr uint8_t kFlagHasMxFp8          = static_cast<uint8_t>(1u << 6);
inline constexpr uint8_t kFlagInitialized       = static_cast<uint8_t>(1u << 7);

// One L1D cache line (64 B) POD holding per-GPU queried hardware capabilities.
struct alignas(64) DeviceProfile {
    int32_t  device_id;
    int32_t  cc;                           // major * 10 + minor (0 if invalid or non-CUDA)
    int32_t  sm_count;
    int32_t  l2_cache_bytes;
    int32_t  max_persist_l2_bytes;
    int32_t  max_access_policy_win_bytes;
    int32_t  max_smem_optin_bytes;
    int32_t  max_blocks_per_sm;
    int32_t  max_threads_per_sm;
    int32_t  max_regs_per_sm;
    int32_t  driver_version;
    uint32_t vram_total_mib;               // From cuDeviceTotalMem (never cudaMemGetInfo in capture)
    uint8_t  l2_tier;                      // L2CacheTier
    uint8_t  flags;                        // kFlag* bitmask
    uint8_t  gdn_tc_tiles_per_head;        // 4 unconditionally in PR1
    uint8_t  qsa_worksteal_occ_cap;        // Clamped [1, 2]
    uint8_t  reserved_[12];                // Explicit zero padding to 64 B cache line

    constexpr bool is_cuda() const noexcept { return (flags & kFlagIsCuda) != 0u; }
    constexpr bool is_wddm() const noexcept { return (flags & kFlagIsWddm) != 0u; }
    constexpr bool tdr_watchdog_active() const noexcept { return (flags & kFlagTdrWatchdog) != 0u; }
    constexpr bool supports_l2_persist() const noexcept { return (flags & kFlagSupportsL2Persist) != 0u; }
    constexpr bool has_fp8_tensor_core() const noexcept { return (flags & kFlagHasFp8TensorCore) != 0u; }
    constexpr bool has_fp4_mma() const noexcept { return (flags & kFlagHasFp4Mma) != 0u; }
    constexpr bool has_mxfp8() const noexcept { return (flags & kFlagHasMxFp8) != 0u; }
    constexpr bool is_initialized() const noexcept { return (flags & kFlagInitialized) != 0u; }
    constexpr L2CacheTier tier() const noexcept { return static_cast<L2CacheTier>(l2_tier); }
    constexpr int32_t cc_major() const noexcept { return cc / 10; }
    constexpr int32_t cc_minor() const noexcept { return cc % 10; }
};

static_assert(sizeof(DeviceProfile) <= 64, "DeviceProfile must fit within a single 64-byte L1D cache line");
static_assert(alignof(DeviceProfile) == 64, "DeviceProfile must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<DeviceProfile>, "DeviceProfile must be trivially copyable");
static_assert(std::is_standard_layout_v<DeviceProfile>, "DeviceProfile must be standard layout");
static_assert(std::is_trivially_destructible_v<DeviceProfile>, "DeviceProfile must be trivially destructible");

inline constexpr L2CacheTier classify_l2_cache_tier(int32_t l2_cache_bytes) noexcept {
    if (l2_cache_bytes <= 0) return L2CacheTier::kUnknown;
    if (l2_cache_bytes < kDeviceProfileL2SmallMaxB) return L2CacheTier::kSmall;
    if (l2_cache_bytes < kDeviceProfileL2MediumMaxB) return L2CacheTier::kMedium;
    return L2CacheTier::kLarge;
}

inline constexpr DeviceProfile make_fallback_device_profile_agx(int32_t device_id) noexcept {
    DeviceProfile p{};
    p.device_id             = device_id;
    p.cc                    = 0;
    p.sm_count              = 0;
    p.l2_cache_bytes        = 0;
    p.max_persist_l2_bytes  = 0;
    p.max_access_policy_win_bytes = 0;
    p.max_smem_optin_bytes  = 0;
    p.max_blocks_per_sm     = 0;
    p.max_threads_per_sm    = 0;
    p.max_regs_per_sm       = 0;
    p.driver_version        = 0;
    p.vram_total_mib        = 0u;
    p.l2_tier               = static_cast<uint8_t>(L2CacheTier::kUnknown);
    p.flags                 = 0u;
    p.gdn_tc_tiles_per_head = 4u;
    p.qsa_worksteal_occ_cap = 2u;
    return p;
}

struct DeviceProfileRawAttrs {
    int32_t  device_id                   = 0;
    int32_t  cc_major                    = 0;
    int32_t  cc_minor                    = 0;
    int32_t  sm_count                    = 0;
    int32_t  l2_cache_bytes              = 0;
    int32_t  max_persist_l2_bytes        = 0;
    int32_t  max_access_policy_win_bytes = 0;
    int32_t  max_smem_optin_bytes        = 0;
    int32_t  max_blocks_per_sm           = 0;
    int32_t  max_threads_per_sm          = 0;
    int32_t  max_regs_per_sm             = 0;
    int32_t  driver_version              = 0;
    uint32_t vram_total_mib              = 0u;
    bool     is_cuda                     = false;
    bool     is_wddm                     = false;
    bool     kernel_exec_timeout         = false;
};

inline constexpr DeviceProfile build_device_profile_from_attrs_agx(const DeviceProfileRawAttrs& raw) noexcept {
    DeviceProfile p = make_fallback_device_profile_agx(raw.device_id);
    const int32_t maj = raw.cc_major > 0 ? raw.cc_major : 0;
    const int32_t mnr = raw.cc_minor >= 0 ? raw.cc_minor : 0;
    const int32_t cc  = (raw.is_cuda && maj > 0) ? (maj * 10 + mnr) : 0;

    p.cc                          = cc;
    p.sm_count                    = raw.sm_count > 0 ? raw.sm_count : 0;
    p.l2_cache_bytes              = raw.l2_cache_bytes > 0 ? raw.l2_cache_bytes : 0;
    p.max_persist_l2_bytes        = raw.max_persist_l2_bytes > 0 ? raw.max_persist_l2_bytes : 0;
    p.max_access_policy_win_bytes = raw.max_access_policy_win_bytes > 0 ? raw.max_access_policy_win_bytes : 0;
    p.max_smem_optin_bytes        = raw.max_smem_optin_bytes > 0 ? raw.max_smem_optin_bytes : 0;
    p.max_blocks_per_sm           = raw.max_blocks_per_sm > 0 ? raw.max_blocks_per_sm : 0;
    p.max_threads_per_sm          = raw.max_threads_per_sm > 0 ? raw.max_threads_per_sm : 0;
    p.max_regs_per_sm             = raw.max_regs_per_sm > 0 ? raw.max_regs_per_sm : 0;
    p.driver_version              = raw.driver_version > 0 ? raw.driver_version : 0;
    p.vram_total_mib              = raw.vram_total_mib;
    p.l2_tier                     = static_cast<uint8_t>(classify_l2_cache_tier(p.l2_cache_bytes));

    uint8_t f = kFlagInitialized;
    if (raw.is_cuda && cc > 0) {
        f = static_cast<uint8_t>(f | kFlagIsCuda);
        if (cc >= 89) {
            f = static_cast<uint8_t>(f | kFlagHasFp8TensorCore);
        }
        // Consumer/workstation Blackwell (sm_120 / sm_121) FP4 MMA is distinct from
        // Datacenter tcgen05 (sm_100 / sm_103).
        if (cc == 120 || cc == 121) {
            f = static_cast<uint8_t>(f | kFlagHasFp4Mma);
        }
        if (cc >= 100) {
            f = static_cast<uint8_t>(f | kFlagHasMxFp8);
        }
    }
    if (raw.is_wddm) {
        f = static_cast<uint8_t>(f | kFlagIsWddm);
    }
    if (raw.kernel_exec_timeout || raw.is_wddm) {
        f = static_cast<uint8_t>(f | kFlagTdrWatchdog);
    }
    if (raw.is_cuda && cc > 0 && p.max_persist_l2_bytes > 0 && !raw.is_wddm) {
        f = static_cast<uint8_t>(f | kFlagSupportsL2Persist);
    }
    p.flags = f;

    // PR1 keeps gdn_tc_tiles_per_head unconditionally at 4 (bit-exact on 4090/3090).
    p.gdn_tc_tiles_per_head = 4u;
    const int32_t occ_raw   = p.max_blocks_per_sm > 0 ? p.max_blocks_per_sm : 2;
    p.qsa_worksteal_occ_cap = static_cast<uint8_t>(occ_raw < 1 ? 1 : (occ_raw > 2 ? 2 : occ_raw));
    return p;
}

struct DevicePolicyOverrides {
    bool     disable_auto                  = false;  // STRATA_DEVICE_PROFILE_DISABLE_AUTO=1 / STRATA_DEFAULTS=026
    bool     l2_hot_arena_opt_in           = false;  // STRATA_L2_HOT_ARENA=1 (default OFF)
    uint64_t l2_hot_arena_max_cap_bytes    = kDeviceProfileL2HotHardCapB;
    int32_t  gdn_tc_tiles_per_head_override = 0;     // STRATA_GDN_TC_TILES_PER_HEAD (alias STRATA_GDN_TC_NTL); 0 = auto
    int32_t  max_blocks_for_worksteal      = 0;      // Live occupancy override; 0 = derive from profile
    bool     wddm_allow_long_tdr_spin      = false;  // Explicit opt-in when Windows TdrDelay >= 60 s
    int32_t  green_ctx_prefill_pct         = 0;      // 0 = default 50%, otherwise 1..99
    uint64_t host_ram_total_mib            = 0ull;   // 0 = unknown
    uint64_t host_ram_avail_mib            = 0ull;   // 0 = unknown
    bool     has_lora_shexp                = false;  // Exclude LoRA-targeted shexp from L2 hot arena
    bool     has_unquantized_bf16_pack     = false;  // Exclude !ref.quantized() BF16 packs from L2 hot arena
};

struct DevicePolicy {
    bool     auto_enabled                   = false;
    bool     is_pre_silicon_sku             = false;  // True for unowned sm_120 / sm_121 targets
    uint8_t  gdn_tc_tiles_per_head          = 4u;     // Strictly in {2, 4, 8}; PR1 default = 4
    bool     gdn_ntl_override_rejected      = false;  // True if invalid {3, 5, 6, ...} override was rejected
    uint8_t  qsa_worksteal_occ_cap          = 2u;     // Strictly clamped [1, 2]
    int32_t  qsa_worksteal_workers          = 2;      // Clamped [1, kDeviceProfileWorkstealMax]
    bool     l2_hot_arena_eligible          = false;  // L2 >= 64 MiB && !is_wddm && is_cuda && cc >= 89
    bool     l2_hot_arena_enabled           = false;  // Default OFF; true only when opted-in && eligible
    uint64_t l2_hot_arena_cap_bytes         = 0ull;   // 256 B aligned, <= min(48M, L2-24M, persist, win)
    bool     l2_hot_arena_exclude_shexp     = false;
    bool     l2_hot_arena_exclude_unquant   = false;
    int32_t  bn128_min_rows                 = kDeviceProfileBn128MinRows;
    bool     wddm_disable_gpu_spin_handoff  = false;
    int32_t  spin_wait_timeout_ms           = kDeviceProfileDefaultSpinMs;
    int32_t  prefill_slice_cap_ms           = 0;      // 400 ms on TDR watchdog, 0 = uncapped
    int32_t  prefill_chunk_cap_tdr          = 0;      // 2048 only when tdr && sm < 32; 0 = uncapped (4070 uncapped)
    uint64_t wddm_max_host_register_bytes   = 0ull;   // 64 MiB on WDDM, 0 = no WDDM skip cap
    bool     supports_cuda_ipc              = false;
    bool     green_ctx_supported            = false;
    int32_t  green_ctx_sm_align             = 0;
    int32_t  green_ctx_min_part             = 0;
    int32_t  green_ctx_prefill_sms          = 0;
    int32_t  green_ctx_decode_sms           = 0;
    int32_t  green_ctx_remainder_sms        = 0;
    uint32_t green_ctx_split_flags          = 0u;     // 1u (IGNORE_SM_COSCHEDULING) on driver >= 12050, 0u on 12.4
    bool     green_ctx_use_124_stream_api   = false;
    bool     ple_io_demote_to_mmap          = false;  // True when host RAM < 48 GiB
    bool     kqp_min_vram_eligible          = false;  // True when vram_total_mib >= 11264 (skip 8 GB cards)
    bool     supports_fp8_tc_path           = false;
    bool     supports_fp4_mma_path          = false;
    bool     supports_mxfp8_path            = false;
    bool     gdn_k128_x_eligible            = false;  // is_cuda && cc >= 89
    bool     hc_soa128_wide_exact_sm89      = false;  // Strictly cc == 89 (0-ULP Ada FP8 path)
};

inline constexpr uint64_t align_down_256_agx(uint64_t bytes) noexcept {
    return bytes & ~uint64_t(kDeviceProfileL2HotAlignB - 1ull);
}

inline constexpr bool is_valid_gdn_tc_tiles_per_head(int32_t ntl) noexcept {
    // Power-of-2 only: {3, 5, 6} are permanently banned for kS=128.
    return ntl == 2 || ntl == 4 || ntl == 8;
}

// 100% pure CPU policy derivation function (no CUDA calls, no I/O, no locks).
inline constexpr DevicePolicy derive_device_policy_agx(const DeviceProfile& p,
                                                       const DevicePolicyOverrides& ov) noexcept {
    DevicePolicy pol{};
    const bool valid_cuda = p.is_cuda() && p.cc > 0;
    pol.auto_enabled       = valid_cuda && !ov.disable_auto;
    pol.is_pre_silicon_sku = valid_cuda && (p.cc == 120 || p.cc == 121);

    // 1. GDN TC tiles per head: PR1 default is unconditionally 4 on sm_86/89/120+.
    //    Explicit overrides are accepted strictly in {2, 4, 8}; {3, 5, 6} are permanently banned.
    if (ov.gdn_tc_tiles_per_head_override != 0) {
        if (is_valid_gdn_tc_tiles_per_head(ov.gdn_tc_tiles_per_head_override)) {
            pol.gdn_tc_tiles_per_head = static_cast<uint8_t>(ov.gdn_tc_tiles_per_head_override);
        } else {
            pol.gdn_tc_tiles_per_head     = 4u;
            pol.gdn_ntl_override_rejected = true;
        }
    } else {
        pol.gdn_tc_tiles_per_head = 4u;
    }

    // 2. QSA FlashDec worksteal occupancy cap: strictly clamped [1, 2].
    const int32_t occ_in = ov.max_blocks_for_worksteal > 0
                               ? ov.max_blocks_for_worksteal
                               : (p.qsa_worksteal_occ_cap > 0 ? static_cast<int32_t>(p.qsa_worksteal_occ_cap) : 2);
    const int32_t occ_clamped = occ_in < 1 ? 1 : (occ_in > 2 ? 2 : occ_in);
    pol.qsa_worksteal_occ_cap = static_cast<uint8_t>(occ_clamped);
    const int64_t safe_sms    = p.sm_count > 0 ? static_cast<int64_t>(p.sm_count) : 1;
    const int64_t raw_workers = safe_sms * static_cast<int64_t>(occ_clamped);
    pol.qsa_worksteal_workers = static_cast<int32_t>(
        raw_workers < 1 ? 1 : (raw_workers > kDeviceProfileWorkstealMax ? kDeviceProfileWorkstealMax : raw_workers));

    // 3. L2 Hot Arena: default OFF. When opted-in, strictly requires:
    //    is_cuda && cc >= 89 && L2 >= 64 MiB && !is_wddm && supports_l2_persist && persist>0 && win>0.
    //    Cap = align_down_256(min({max_cap, 48 MiB, L2 - 24 MiB, max_persist, max_window})).
    pol.l2_hot_arena_exclude_shexp   = ov.has_lora_shexp;
    pol.l2_hot_arena_exclude_unquant = ov.has_unquantized_bf16_pack;
    if (valid_cuda && p.cc >= 89 && !p.is_wddm() && p.supports_l2_persist() &&
        p.l2_cache_bytes > 0 && static_cast<uint64_t>(p.l2_cache_bytes) >= kDeviceProfileL2HotMinL2B &&
        p.max_persist_l2_bytes > 0 && p.max_access_policy_win_bytes > 0) {
        uint64_t cap = kDeviceProfileL2HotHardCapB;
        if (ov.l2_hot_arena_max_cap_bytes < cap) cap = ov.l2_hot_arena_max_cap_bytes;
        const uint64_t l2_headroom = static_cast<uint64_t>(p.l2_cache_bytes) - kDeviceProfileL2HotReserveB;
        if (l2_headroom < cap) cap = l2_headroom;
        const uint64_t persist_b = static_cast<uint64_t>(p.max_persist_l2_bytes);
        if (persist_b < cap) cap = persist_b;
        const uint64_t win_b = static_cast<uint64_t>(p.max_access_policy_win_bytes);
        if (win_b < cap) cap = win_b;
        cap = align_down_256_agx(cap);
        if (cap > 0ull) {
            pol.l2_hot_arena_eligible  = true;
            pol.l2_hot_arena_cap_bytes = cap;
            pol.l2_hot_arena_enabled   = pol.auto_enabled && ov.l2_hot_arena_opt_in;
        }
    }

    // 4. BN128 minimum rows: keep stock exact 65.
    pol.bn128_min_rows = kDeviceProfileBn128MinRows;

    // 5. WDDM / TDR watchdog safety:
    //    - NEVER clamp spin-waits to 250 ms (long prefills take 400-1200 ms on WDDM/WSL2).
    //    - On tdr_watchdog_active, disable GPU-spin cross-stage prefill handoff unless
    //      explicitly overridden (TdrDelay >= 60 s), set spin timeout to 1200 ms (<= 0.60 * 2000 ms)
    //      and prefill slice cap to 400 ms.
    //    - Do NOT cap prefill chunk on 46-SM RTX 4070; cap <= 2048 ONLY if tdr && sm_count < 32.
    if (p.tdr_watchdog_active()) {
        pol.wddm_disable_gpu_spin_handoff = !ov.wddm_allow_long_tdr_spin;
        pol.spin_wait_timeout_ms          = ov.wddm_allow_long_tdr_spin ? kDeviceProfileDefaultSpinMs : kDeviceProfileTdrSpinMs;
        pol.prefill_slice_cap_ms          = ov.wddm_allow_long_tdr_spin ? 0 : kDeviceProfileTdrSliceCapMs;
        if (p.sm_count > 0 && p.sm_count < 32) {
            pol.prefill_chunk_cap_tdr = kDeviceProfileTdrSmallSmCap;
        }
    } else {
        pol.wddm_disable_gpu_spin_handoff = false;
        pol.spin_wait_timeout_ms          = kDeviceProfileDefaultSpinMs;
        pol.prefill_slice_cap_ms          = 0;
        pol.prefill_chunk_cap_tdr         = 0;
    }

    pol.wddm_max_host_register_bytes = p.is_wddm() ? kDeviceProfileWddmHostRegCap : 0ull;
    pol.supports_cuda_ipc            = valid_cuda && !p.is_wddm();

    // 6. Green Context SM Split (Ampere 4-SM align, Ada/Hopper/Blackwell 8-SM align).
    //    Pass CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING (1u) on driver >= 12050 (0u on 12.4)
    //    so 12-SM GPCs (AD103 / GB203) split without CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION.
    if (valid_cuda && p.cc >= 80 && p.driver_version >= 12040) {
        const int32_t align    = (p.cc >= 89) ? 8 : 4;
        const int32_t min_part = align;
        pol.green_ctx_sm_align           = align;
        pol.green_ctx_min_part           = min_part;
        pol.green_ctx_split_flags        = (p.driver_version >= 12050) ? 1u : 0u;
        pol.green_ctx_use_124_stream_api = (p.driver_version >= 12040 && p.driver_version < 12050);

        const int32_t usable = (p.sm_count > 0) ? ((p.sm_count / align) * align) : 0;
        if (usable >= 2 * min_part) {
            const int32_t pct    = (ov.green_ctx_prefill_pct > 0 && ov.green_ctx_prefill_pct < 100)
                                       ? ov.green_ctx_prefill_pct
                                       : 50;
            const int32_t raw_pf = static_cast<int32_t>((static_cast<int64_t>(usable) * pct) / 100);
            int32_t pf           = (raw_pf / align) * align;
            if (pf < min_part) pf = min_part;
            if (pf > usable - min_part) pf = usable - min_part;
            const int32_t dec = usable - pf;
            const int32_t rem = p.sm_count - usable;
            pol.green_ctx_supported     = true;
            pol.green_ctx_prefill_sms   = pf;
            pol.green_ctx_decode_sms    = dec;
            pol.green_ctx_remainder_sms = rem;
        }
    }

    // 7. Host RAM PLE demotion & 12 GB KQP eligibility floor (skip 8 GB cards).
    pol.ple_io_demote_to_mmap =
        (ov.host_ram_total_mib > 0ull && ov.host_ram_total_mib < kDeviceProfilePleRamMinMib) ||
        (ov.host_ram_avail_mib > 0ull && ov.host_ram_avail_mib < kDeviceProfilePleRamMinMib);
    pol.kqp_min_vram_eligible = (p.vram_total_mib >= kDeviceProfileKqpMinVramMib);

    // 8. Architecture-specific kernel capability predicates.
    pol.supports_fp8_tc_path      = p.has_fp8_tensor_core();
    pol.supports_fp4_mma_path     = p.has_fp4_mma();
    pol.supports_mxfp8_path       = p.has_mxfp8();
    pol.gdn_k128_x_eligible       = valid_cuda && p.cc >= 89;
    pol.hc_soa128_wide_exact_sm89 = valid_cuda && p.cc == 89;

    return pol;
}

// =================================================================================================
// Runtime Query, Pre-Warm & Environment Helpers (implemented in src/agx/core/device_profile_agx.cpp)
// =================================================================================================

// Non-throwing WSL2 /dev/dxg detector (POSIX ::access on Linux, false elsewhere).
bool detect_wsl2_dxg_agx() noexcept;

// Lock-free hot-read per-device hardware profile (0 <= device_id < 64; explicit device_id required).
// Cold path wraps attribute queries in ScopedCaptureRelaxed and never calls cudaSetDevice,
// cudaGetDeviceProperties, or cudaMemGetInfo. Transient capture errors return an uninitialized
// conservative fallback without poisoning the cache slot.
DeviceProfile device_profile_agx(int device_id) noexcept;

// Cold-side cached PCI bus ID string for device_id (empty string if unavailable).
const char* device_profile_pci_bus_id_agx(int device_id) noexcept;

// Pre-warm cached DeviceProfile entries for all visible CUDA devices before worker threads or
// CUDA Graph capture begin. Returns the number of devices successfully warmed.
int prewarm_device_profiles_agx() noexcept;

// Enforce CUDA_DEVICE_ORDER=PCI_BUS_ID (when unset) and pre-warm device profiles at startup.
int enforce_pci_bus_id_and_prewarm_device_profiles_agx() noexcept;

// Read policy override flags via std::getenv (zero env.hpp dependency):
//   - STRATA_DEVICE_PROFILE_DISABLE_AUTO=1 (or STRATA_DEFAULTS=026)
//   - STRATA_L2_HOT_ARENA=1
//   - STRATA_GDN_TC_TILES_PER_HEAD=<2|4|8> (1-release fallback alias: STRATA_GDN_TC_NTL)
DevicePolicyOverrides read_device_policy_overrides_from_env_agx() noexcept;

// Convenience wrapper combining device_profile_agx(device_id) and env overrides.
DevicePolicy device_policy_agx(int device_id) noexcept;

// Deterministic CPU test hooks (for multi-threaded TSan / capture-error fault injection tests).
using DeviceProfileQueryFn = bool (*)(int device_id,
                                      DeviceProfile& out,
                                      char pci_bus_id_out[16],
                                      bool& transient_capture_err) noexcept;

void device_profile_reset_for_tests_agx() noexcept;
void device_profile_set_query_hook_for_tests_agx(DeviceProfileQueryFn fn) noexcept;

}  // namespace strata::agx
