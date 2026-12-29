#pragma once
// include/strata/agx/marlin_runtime_agx.hpp - Live runtime wiring & sealed slot registry for
// Marlin pre-swizzled Tensor-Core MoE weights (`STRATA_MARLIN_REPACK=1`, default OFF).
//
// Pure C++ header (zero CUDA header dependencies): safe for host-only TUs, sidecar tests, and
// upstream hooks (`expert_nibble.hpp`, `verify.cpp`, `prefill.cpp`, `generate.cpp`).

#include "strata/agx/moe_kqp_marlin_env.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {
class ExpertCache;
}  // namespace strata::core

namespace strata::agx {

/// Per-layer replace-and-free Marlin slot specification (`pack-trunk40 v2`, Q4_K & IQ4_XS pairs).
struct MarlinLayerSpec {
    bool     on = false;
    int      gu_type = -1;
    int      d_type = -1;
    int64_t  n_embd = 0;
    int64_t  n_ff = 0;
    uint64_t raw_bytes = 0;
    uint64_t raw_up_off = 0;
    uint64_t raw_down_off = 0;
    uint64_t marlin_up_off = 0;
    uint64_t marlin_down_off = 0;
    uint64_t slot_bytes = 0;
};

/// Startup option snapshot inspected by `marlin_boot_plan_agx` before any VRAM cache allocation.
struct MarlinBootOpts {
    bool    kv_grow = false;
    bool    vram_elastic = false;
    bool    peer_on = false;
    bool    any_remote_cache = false;
    bool    no_capture = false;
    int     spec = 0;
    int     batch = 0;
    bool    has_expert_profile = false;
    int64_t expert_cache = 0;
    bool    nibble_any_on = false;
};

/// Stage cache descriptor handed to `marlin_repack_all_caches_agx` after startup profile fill.
struct MarlinStageCache {
    int                        dev = -1;     // -1 = primary active CUDA device (resolved via cudaGetDevice)
    strata::core::ExpertCache* cache = nullptr;
    int64_t                    lb = 0;
    int64_t                    le = 0;
};

// =================================================================================================
// Process-Wide Runtime State & O(log S) Device Slot Registry (defined in `src/agx/env.cpp` / strata_core)
// =================================================================================================

/// True iff `STRATA_MARLIN_REPACK=1` planned at least one trunk MoE layer for this process.
bool marlin_any_on_agx() noexcept;

/// True iff trunk layer `layer` uses sealed Marlin pre-swizzled VRAM slots.
bool marlin_layer_on_agx(int64_t layer) noexcept;

/// Returns per-layer Marlin spec (all-off default when `layer` is inactive or out of range).
const MarlinLayerSpec& marlin_layer_spec_agx(int64_t layer) noexcept;

/// Slot byte size for layer `layer`: Marlin sized-slot bytes (+48 KiB/expert on q4_lite) when active,
/// else `raw_bytes` unchanged.
uint64_t marlin_slot_bytes_agx(int64_t layer, uint64_t raw_bytes) noexcept;

/// Fail-closed abort backstop if a sealed Marlin layer ever reaches a raw-GGUF compute or copy path.
void marlin_guard_raw_agx(int64_t layer, const char* where) noexcept;

/// O(log S) host lookup (2-compare arena bounds filter + binary search) mapping a device expert slot
/// pointer on `dev` to its Marlin layer index, or `-1` if `ptr` is not a sealed Marlin slot.
int marlin_lookup_ptr_layer_agx(int dev, const void* ptr) noexcept;

/// Install the planned per-layer Marlin table (boot planner & standalone tests).
void marlin_set_layers_agx(std::vector<MarlinLayerSpec> specs) noexcept;

/// Register all sealed Marlin slot pointers on `dev` (sorted ascending by address).
void marlin_register_device_slots_agx(int dev, uintptr_t base, uintptr_t end,
                                      std::vector<std::pair<uintptr_t, int16_t>> sorted_slots) noexcept;

/// Clear all Marlin runtime layer tables and device slot registries (intended for unit tests).
void marlin_clear_runtime_for_tests_agx() noexcept;

// =================================================================================================
// Boot Planning & In-Slot GPU D2D Repack (`src/agx/core/marlin_runtime_agx.cpp` / strata_engine)
// =================================================================================================

/// Evaluates `STRATA_MARLIN_REPACK=1` eligibility before cache sizing. When active, populates
/// `marlin_set_layers_agx(...)` and enforces `adapt_swaps = 0`, `peer_adapt_swaps = 0`, and
/// `no_prefill_borrow = true`. When off or refused, leaves all layers off (warning on refusal).
bool marlin_boot_plan_agx(const MarlinBootOpts& opts, int& adapt_swaps, int& peer_adapt_swaps,
                          bool& no_prefill_borrow) noexcept;

/// Verifies 100% VRAM residency of all Marlin layers, repacks every Marlin expert in-slot via a
/// transient ~2 MiB D2D scratch buffer, verifies expert 0 of every Marlin layer bit-exact against
/// CPU `repack_*_to_marlin_v2` AND lossless `unpack_marlin_v2_to_*`, calls `ExpertCache::seal()`,
/// and registers every Marlin slot pointer in `MarlinDeviceRegistry`.
bool marlin_repack_all_caches_agx(const std::vector<MarlinStageCache>& caches,
                                  int64_t n_layers, int64_t n_expert, std::string& err) noexcept;

/// Thin helper invoked from `generate.cpp`'s 2-line boot hook to assemble stage cache descriptors.
template <typename StagePtrVec>
inline bool marlin_repack_stage_caches_agx(strata::core::ExpertCache& xcache,
                                           const StagePtrVec& stages,
                                           const std::vector<int64_t>& split_at,
                                           bool multi_gpu,
                                           int64_t n_layers,
                                           int64_t n_expert,
                                           std::string& err) noexcept {
    std::vector<MarlinStageCache> caches;
    caches.reserve(1u + stages.size());
    const int64_t le0 = (multi_gpu && !split_at.empty()) ? static_cast<int64_t>(split_at[0]) : n_layers;
    caches.push_back(MarlinStageCache{-1, &xcache, 0, le0});
    for (const auto& stp : stages) {
        if (stp != nullptr) {
            caches.push_back(MarlinStageCache{stp->dev, &stp->cache, stp->lb, stp->le});
        }
    }
    return marlin_repack_all_caches_agx(caches, n_layers, n_expert, err);
}

}  // namespace strata::agx
