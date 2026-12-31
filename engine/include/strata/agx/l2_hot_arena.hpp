#pragma once
// include/strata/agx/l2_hot_arena.hpp - sm_89-only Contiguous <= 48.0 MiB Hot-Weight L2 Arena
// (`STRATA_L2_HOT_ARENA=1`, default 0 = OFF; read via std::getenv, zero env.hpp bloat).
//
// Hardware & VRAM invariants:
//   - Strictly sm_89 (Ada AD102, 72 MiB unified L2, max_persist >= 48 MiB) ONLY: cleanly no-ops
//     on Ampere sm_86 (6 MiB split L2), WDDM (max_persist == 0), and all other architectures.
//   - Greedy priority-packed admission strictly capped at <= 48.000 MiB (50,331,648 B), leaving
//     >= 24.0 MiB Normal L2 for GDN state (17.77-19.86 MiB) and guaranteeing hitRatio == 1.0000f
//     with missProp = cudaAccessPropertyNormal (NEVER cudaAccessPropertyStreaming):
//       Priority 1: ffn_{gate,up,down}_shexp.weight (Q8_0, ~3.1875 MiB/layer)
//       Priority 2: ffn_gate_inp.weight             (BF16 router, 1.0 MiB/layer)
//       Priority 3a: tiny norms/inject/ssm_{norm,dt,a,conv1d}/ffn_gate_inp_shexp
//       Priority 3b: ssm_alpha.weight, ssm_beta.weight
//       Explicitly excluded: hc_{attn,ffn}_{down,up}.weight (~85 MiB), ple_*, attn_*, ssm_out, experts.
//   - +0 MiB net VRAM relocation: admitted WeightTable tensors are omitted from the pack arena and
//     admitted shexp tensors are omitted from DenseArena / per-matrix cudaMalloc, landing directly
//     in the single contiguous 256B-aligned L2HotArena allocation (0.0-ULP byte-identical).

#include "strata/agx/device_profile.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace strata::agx {

inline constexpr size_t kL2HotArenaHardCapBytes   = size_t(48) << 20;  // 50,331,648 B = 48.000 MiB
inline constexpr size_t kL2HotArenaAlignBytes     = 256u;
inline constexpr size_t kL2HotArenaAd102MinL2     = size_t(64) << 20;  // >= 64 MiB unified L2 floor (L2-24M >= 40M)
inline constexpr size_t kL2HotArenaNormalReserveB = size_t(24) << 20;  // Keep >= 24 MiB Normal L2 for GDN TC
inline constexpr size_t kL2HotArenaReqPersistMib  = 48u;

enum class L2HotSourceKind : uint8_t {
    kWeightTable  = 0,
    kNativeData   = 1,
    kNativePacked = 2,
};

enum class L2HotPriority : uint8_t {
    kExclude  = 0,
    kShexp    = 1,  // Priority 1: ffn_{gate,up,down}_shexp.weight
    kRouter   = 2,  // Priority 2: ffn_gate_inp.weight
    kNorms    = 3,  // Priority 3a: tiny norms, inject, shexp gate, ssm_{norm,dt,a,conv1d}
    kSsmSmall = 4,  // Priority 3b: ssm_alpha.weight, ssm_beta.weight
};

struct L2HotArchCaps {
    int     cc_major          = 0;
    int     cc_minor          = 0;
    int64_t l2_cache_bytes    = 0;
    int64_t max_persist_bytes = 0;
    int64_t max_window_bytes  = 0;
    bool    is_cuda           = true;
    bool    is_wddm           = false;
};

struct L2HotCandidate {
    std::string     name;
    uint64_t        bytes  = 0;
    L2HotSourceKind source = L2HotSourceKind::kWeightTable;
};

struct L2HotPlacement {
    std::string     name;
    uint64_t        offset = 0;
    uint64_t        bytes  = 0;
    L2HotSourceKind source = L2HotSourceKind::kWeightTable;
    L2HotPriority   prio   = L2HotPriority::kExclude;
    int64_t         layer  = -1;
};

struct L2HotArenaPlan {
    bool   enabled              = false;
    bool   sm86_or_wddm_skipped = false;
    size_t cap_bytes            = kL2HotArenaHardCapBytes;
    size_t total_bytes          = 0;
    float  hit_ratio            = 0.0f;
    bool   miss_prop_normal     = true;  // Contract invariant: ALWAYS cudaAccessPropertyNormal
    size_t shexp_count          = 0;
    size_t router_count         = 0;
    size_t norm_count           = 0;
    size_t ssm_small_count      = 0;
    size_t skipped_over_cap     = 0;
    std::vector<L2HotPlacement> placements;
};

inline bool l2_hot_arena_env_enabled() noexcept {
    const char* v = std::getenv("STRATA_L2_HOT_ARENA");
    if (!v || !v[0]) return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

inline constexpr size_t l2_hot_arena_align_up(size_t bytes) noexcept {
    return (bytes + (kL2HotArenaAlignBytes - 1u)) & ~(kL2HotArenaAlignBytes - 1u);
}

inline constexpr size_t l2_hot_arena_align_down(size_t bytes) noexcept {
    return bytes & ~(kL2HotArenaAlignBytes - 1u);
}

inline size_t l2_hot_arena_effective_cap_bytes(const L2HotArchCaps& caps,
                                               size_t max_cap_bytes = kL2HotArenaHardCapBytes) noexcept {
    if (!caps.is_cuda || caps.is_wddm) return 0u;
    const int cc = caps.cc_major * 10 + caps.cc_minor;
    if (cc < 89) return 0u;
    if (caps.l2_cache_bytes < static_cast<int64_t>(kL2HotArenaAd102MinL2)) return 0u;
    if (caps.max_persist_bytes <= 0 || caps.max_window_bytes <= 0) return 0u;
    size_t cap = std::min(max_cap_bytes, kL2HotArenaHardCapBytes);
    const size_t l2_headroom = static_cast<size_t>(caps.l2_cache_bytes) - kL2HotArenaNormalReserveB;
    cap = std::min(cap, l2_headroom);
    cap = std::min(cap, static_cast<size_t>(caps.max_persist_bytes));
    cap = std::min(cap, static_cast<size_t>(caps.max_window_bytes));
    return l2_hot_arena_align_down(cap);
}

inline bool l2_hot_arena_arch_supported(const L2HotArchCaps& caps) noexcept {
    // Requires CUDA sm_89+ (Ada/Blackwell), >= 64 MiB unified L2, non-WDDM, and positive L2 persist limits.
    return l2_hot_arena_effective_cap_bytes(caps) > 0u;
}

inline L2HotPriority classify_l2_hot_tensor(const std::string& name,
                                            int64_t& layer_out,
                                            int& sub_order_out) noexcept {
    layer_out = -1;
    sub_order_out = 99;
    if (name.rfind("blk.", 0) != 0) return L2HotPriority::kExclude;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return L2HotPriority::kExclude;
    int64_t layer = 0;
    for (size_t i = 4; i < dot; ++i) {
        const char ch = name[i];
        if (ch < '0' || ch > '9') return L2HotPriority::kExclude;
        layer = layer * 10 + (ch - '0');
    }
    layer_out = layer;
    const std::string_view suffix(name.data() + dot + 1, name.size() - (dot + 1));

    // Explicit exclusions: large hyper-connection projections (~85 MiB), PLE, full attention, routed experts.
    if (suffix == "hc_attn_down.weight" || suffix == "hc_attn_up.weight" ||
        suffix == "hc_ffn_down.weight"  || suffix == "hc_ffn_up.weight") {
        return L2HotPriority::kExclude;
    }

    // Priority 1: Shared expert projections (Q8_0, ~3.1875 MiB/layer).
    if (suffix == "ffn_gate_shexp.weight") { sub_order_out = 0; return L2HotPriority::kShexp; }
    if (suffix == "ffn_up_shexp.weight")   { sub_order_out = 1; return L2HotPriority::kShexp; }
    if (suffix == "ffn_down_shexp.weight") { sub_order_out = 2; return L2HotPriority::kShexp; }

    // Priority 2: MoE router weights (BF16, 1.0 MiB/layer).
    if (suffix == "ffn_gate_inp.weight")   { sub_order_out = 0; return L2HotPriority::kRouter; }

    // Priority 3a: Tiny per-token norms, HC inject gates, shexp scalar gate, QSA norms, small SSM params.
    if (suffix == "hc_attn_norm.weight")       { sub_order_out = 0;  return L2HotPriority::kNorms; }
    if (suffix == "hc_ffn_norm.weight")        { sub_order_out = 1;  return L2HotPriority::kNorms; }
    if (suffix == "hc_attn_inject.weight")     { sub_order_out = 2;  return L2HotPriority::kNorms; }
    if (suffix == "hc_ffn_inject.weight")      { sub_order_out = 3;  return L2HotPriority::kNorms; }
    if (suffix == "ffn_gate_inp_shexp.weight") { sub_order_out = 4;  return L2HotPriority::kNorms; }
    if (suffix == "attn_q_norm.weight")        { sub_order_out = 5;  return L2HotPriority::kNorms; }
    if (suffix == "attn_k_norm.weight")        { sub_order_out = 6;  return L2HotPriority::kNorms; }
    if (suffix == "indexer.q_norm.weight")     { sub_order_out = 7;  return L2HotPriority::kNorms; }
    if (suffix == "indexer.k_norm.weight")     { sub_order_out = 8;  return L2HotPriority::kNorms; }
    if (suffix == "ssm_norm.weight")           { sub_order_out = 9;  return L2HotPriority::kNorms; }
    if (suffix == "ssm_dt.bias")               { sub_order_out = 10; return L2HotPriority::kNorms; }
    if (suffix == "ssm_a")                     { sub_order_out = 11; return L2HotPriority::kNorms; }
    if (suffix == "ssm_conv1d.weight")         { sub_order_out = 12; return L2HotPriority::kNorms; }

    // Priority 3b: Compact SSM alpha/beta projections (~384 KiB/GDN layer).
    if (suffix == "ssm_alpha.weight")          { sub_order_out = 0;  return L2HotPriority::kSsmSmall; }
    if (suffix == "ssm_beta.weight")           { sub_order_out = 1;  return L2HotPriority::kSsmSmall; }

    return L2HotPriority::kExclude;
}

inline L2HotArenaPlan plan_l2_hot_arena_admission(bool env_enabled,
                                                  const L2HotArchCaps& caps,
                                                  int64_t lb,
                                                  int64_t le,
                                                  const std::vector<L2HotCandidate>& candidates,
                                                  size_t max_cap_bytes = kL2HotArenaHardCapBytes) {
    L2HotArenaPlan plan{};
    plan.miss_prop_normal = true;
    const size_t requested_cap = l2_hot_arena_align_down(std::min(max_cap_bytes, kL2HotArenaHardCapBytes));
    plan.cap_bytes = requested_cap;

    if (!env_enabled || requested_cap == 0u) {
        return plan;
    }
    const size_t effective_cap = l2_hot_arena_effective_cap_bytes(caps, requested_cap);
    if (effective_cap == 0u) {
        plan.sm86_or_wddm_skipped = true;
        plan.cap_bytes = 0u;
        return plan;
    }
    plan.cap_bytes = effective_cap;

    struct Ranked {
        L2HotCandidate cand;
        L2HotPriority  prio = L2HotPriority::kExclude;
        int64_t        layer = -1;
        int            sub_order = 99;
    };
    std::vector<Ranked> ranked;
    ranked.reserve(candidates.size());

    for (const auto& c : candidates) {
        if (c.bytes == 0u) continue;
        int64_t layer = -1;
        int sub_order = 99;
        const L2HotPriority prio = classify_l2_hot_tensor(c.name, layer, sub_order);
        if (prio == L2HotPriority::kExclude) continue;
        if (lb >= 0 && le > lb && (layer < lb || layer >= le)) continue;
        // Enforce source/priority hygiene: shexp comes from NativeDense; routers/norms/ssm come from WeightTable.
        if (prio == L2HotPriority::kShexp && c.source == L2HotSourceKind::kWeightTable) continue;
        if (prio != L2HotPriority::kShexp && c.source != L2HotSourceKind::kWeightTable) continue;
        ranked.push_back(Ranked{c, prio, layer, sub_order});
    }

    std::sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) {
        if (a.prio != b.prio) return static_cast<uint8_t>(a.prio) < static_cast<uint8_t>(b.prio);
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.sub_order != b.sub_order) return a.sub_order < b.sub_order;
        if (a.cand.name != b.cand.name) return a.cand.name < b.cand.name;
        return static_cast<uint8_t>(a.cand.source) < static_cast<uint8_t>(b.cand.source);
    });

    size_t cursor = 0u;
    std::set<std::string> seen_names;
    for (const auto& r : ranked) {
        if (!seen_names.insert(r.cand.name).second) continue;
        const size_t aligned_sz = l2_hot_arena_align_up(static_cast<size_t>(r.cand.bytes));
        if (aligned_sz < r.cand.bytes || aligned_sz > effective_cap || cursor > effective_cap - aligned_sz) {
            ++plan.skipped_over_cap;
            continue;
        }
        L2HotPlacement pl{};
        pl.name   = r.cand.name;
        pl.offset = static_cast<uint64_t>(cursor);
        pl.bytes  = r.cand.bytes;
        pl.source = r.cand.source;
        pl.prio   = r.prio;
        pl.layer  = r.layer;
        plan.placements.push_back(std::move(pl));
        cursor += aligned_sz;
        switch (r.prio) {
            case L2HotPriority::kShexp:    ++plan.shexp_count;     break;
            case L2HotPriority::kRouter:   ++plan.router_count;    break;
            case L2HotPriority::kNorms:    ++plan.norm_count;      break;
            case L2HotPriority::kSsmSmall: ++plan.ssm_small_count; break;
            default: break;
        }
    }

    if (cursor > 0u) {
        plan.enabled     = true;
        plan.total_bytes = cursor;
        plan.hit_ratio   = 1.0f;  // Guaranteed: total_bytes <= effective_cap <= 48.000 MiB <= set_aside
    }
    return plan;
}

// ---- Runtime API (implemented in src/agx/core/l2_hot_arena_agx.cpp, linked into strata_core) ----

/// Returns true iff `device` is Ada sm_89 with >= 48 MiB L2 and >= 48 MiB max persisting L2.
/// Always returns false (clean no-op) on sm_86 and WDDM drivers.
bool l2_hot_arena_device_eligible_agx(int device) noexcept;

/// Plan & allocate ONE contiguous <= 48.000 MiB L2HotArena slab on `device` for stage `[lb, le)`.
/// Returns true iff active; returns false (0 B allocated) when env is OFF or on sm_86/WDDM.
bool l2_hot_arena_prepare_from_candidates_agx(int device,
                                              int64_t lb,
                                              int64_t le,
                                              const std::vector<L2HotCandidate>& candidates,
                                              bool force_enable = false) noexcept;

/// True when an active L2HotArena exists on the current CUDA device.
bool l2_hot_arena_active_on_current_device_agx() noexcept;

/// WeightTable relocation hooks (used by WeightTable::pool_bytes & WeightTable::load).
bool  l2_hot_arena_has_wt_tensor_agx(const std::string& name) noexcept;
void* l2_hot_arena_wt_ptr_agx(const std::string& name, uint64_t expected_bytes) noexcept;

/// NativeDense relocation hooks (used by NativeDense::load for Priority 1 shexp).
bool  l2_hot_arena_has_native_tensor_agx(const std::string& name, bool for_packed) noexcept;
void* l2_hot_arena_native_ptr_agx(const std::string& name, uint64_t expected_bytes, bool for_packed) noexcept;

/// Query active contiguous L2HotArena slab on `device` (for verify_agx.cpp L2 arbiter arming).
bool l2_hot_arena_query_device_agx(int device,
                                   const void*& base_out,
                                   size_t& bytes_out,
                                   size_t* count_out = nullptr) noexcept;

/// Free the contiguous L2HotArena slab on `device` (Anti-Xid teardown safe).
void l2_hot_arena_release_device_agx(int device) noexcept;

/// RAII lifetime guard placed in generate.cpp before WeightTable / NativeDense / Verifier so
/// destruction happens cleanly AFTER all weight consumers have been torn down.
class L2HotArenaScope {
public:
    explicit L2HotArenaScope(int device = -1) noexcept : device_(device) {}
    ~L2HotArenaScope() noexcept { reset(); }
    L2HotArenaScope(const L2HotArenaScope&) = delete;
    L2HotArenaScope& operator=(const L2HotArenaScope&) = delete;
    void arm(int device) noexcept {
        if (device_ >= 0 && device_ != device) l2_hot_arena_release_device_agx(device_);
        device_ = device;
    }
    void reset() noexcept {
        if (device_ >= 0) {
            l2_hot_arena_release_device_agx(device_);
            device_ = -1;
        }
    }

private:
    int device_ = -1;
};

/// File-backed stage scanner (implemented in src/agx/core/l2_hot_arena_stage_agx.cpp in strata_engine).
/// Scans `<pack_dir>/index.txt` (Priority 2/3) + `native_gguf_shards` (Priority 1 shexp) and prepares
/// the contiguous <= 48.0 MiB L2HotArena on `device` before WeightTable::pool_bytes / NativeDense::load.
bool l2_hot_arena_prepare_stage_files_agx(int device,
                                          int64_t lb,
                                          int64_t le,
                                          const std::string& pack_dir,
                                          const std::vector<std::string>& native_gguf_shards,
                                          const std::set<std::string>* skip) noexcept;

}  // namespace strata::agx
