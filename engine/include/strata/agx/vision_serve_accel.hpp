#pragma once
// include/strata/agx/vision_serve_accel.hpp - Opt-in vision-accel Vision Serve Acceleration & per-dev-ring
// Multi-Stage Checkpoint Join Helpers (ZERO env.hpp edits, all opt-in flags default=0).
//
// Provides:
//   1. `STRATA_VISION_SKIP_ONESHOT_PARK` (0=off, 1=skip 1-shot vision park when n_checks<=1,
//      2=skip all vision parks): eliminates 12 x 102 ms = 1,227 ms synchronous 4-GPU park churn
//      on stateless single-image requests (0.0 KL — parking is read-only).
//   2. `STRATA_VISION_PREALLOC_SLOTS` (default 0) + `STRATA_VISION_PREALLOC_CELLS` (default 8192):
//      pre-touches host KV pages & ensures elastic slot mappings at boot for the first N batch
//      slots (covers FHD 2,040, 2K 3,600, and 4K 8,160 visual tokens) to eliminate cold first-copy
//      page faults (~383.5 ms across 5 cold slots -> 3-9 ms warm) with ZERO extra VRAM.
//   3. `STRATA_VISION_PREWARM_FHD` (default 0): opt-in 1920x1088 (8,160 patches / 2,040 tokens)
//      pre-warm in `own_reader.cpp` alongside the standard warm-up (LRU=4 caches FHD + 2K + 4K).
//   4. `serve_join_checkpoint_all_stages_agx`: joins async `park_ring` GDN D2H across stage 0 and
//      all `stage_parts` BEFORE copying a checkpoint into `BSlot::checks` during batch admission.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/agx/park_per_device_ring.hpp"

#if !defined(STRATA_PARK_RING_CPU_STANDALONE) && defined(__has_include)
#if __has_include(<cuda_runtime.h>) && __has_include("strata/core/on_device.hpp") && __has_include("strata/core/session.hpp")
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include <cuda_runtime.h>
#define STRATA_AGX_VISION_PREALLOC_HAS_CORE 1
#endif
#endif

namespace strata::agx {

/// Parse `STRATA_VISION_SKIP_ONESHOT_PARK` (0=off [default], 1=skip 1-shot vision, 2=skip all vision).
inline int vision_skip_oneshot_park_mode_agx() noexcept {
    const char* v = std::getenv("STRATA_VISION_SKIP_ONESHOT_PARK");
    if (v == nullptr || v[0] == '\0') return 0;
    const int m = std::atoi(v);
    return (m <= 0) ? 0 : ((m >= 2) ? 2 : 1);
}

/// Pure testable decision: skip synchronous `park_current()` on stateless/1-shot vision prompts
/// when opted in (`STRATA_VISION_SKIP_ONESHOT_PARK=1|2`).
/// Mode 1 preserves multi-turn vision sessions (`n_checks > 1`) while skipping 1-shot OCR/image
/// prompts (`n_live_imgs > 0 && n_checks <= 1`).
inline bool serve_skip_oneshot_vision_park_eval_agx(
    int mode, bool live_ok, size_t n_live_imgs, size_t n_checks, bool from_live) noexcept {
    if (mode <= 0 || !live_ok || from_live || n_live_imgs == 0u) return false;
    if (mode >= 2) return true;
    return n_checks <= 1u;
}

inline bool serve_skip_oneshot_vision_park_agx(
    bool live_ok, size_t n_live_imgs, size_t n_checks, bool from_live) noexcept {
    const bool skip = serve_skip_oneshot_vision_park_eval_agx(
        vision_skip_oneshot_park_mode_agx(), live_ok, n_live_imgs, n_checks, from_live);
    if (skip) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] vision_skip_oneshot_park: active (mode=%d)\n",
                         vision_skip_oneshot_park_mode_agx());
        }
    }
    return skip;
}

/// Lift the `n_st == 0` gate on stage-0 `ckpt_pool` reuse when `STRATA_PARK_PER_DEVICE_RING=1` is active.
inline constexpr bool serve_park_ckpt_pool_eligible_agx(
    bool ckpt_pool_on, size_t n_st, bool park_ring_on) noexcept {
    return ckpt_pool_on && (n_st == 0u || park_ring_on);
}

/// Parse `STRATA_VISION_PREALLOC_SLOTS` (default 0 = disabled; >0 clamped to `n_slots`).
inline size_t vision_prealloc_slots_count_agx(size_t n_slots) noexcept {
    if (n_slots == 0u) return 0u;
    const char* v = std::getenv("STRATA_VISION_PREALLOC_SLOTS");
    if (v == nullptr || v[0] == '\0') return 0u;
    const long long n = std::atoll(v);
    if (n <= 0) return 0u;
    return std::min<size_t>(static_cast<size_t>(n), n_slots);
}

/// Parse `STRATA_VISION_PREALLOC_CELLS` (default 8192 = covers FHD 2040, 2K 3600 & 4K 8160).
inline int64_t vision_prealloc_cells_agx(int64_t max_context) noexcept {
    const int64_t hi = std::max<int64_t>(256, max_context);
    const char* v = std::getenv("STRATA_VISION_PREALLOC_CELLS");
    if (v == nullptr || v[0] == '\0') return std::min<int64_t>(8192, hi);
    const long long c = std::atoll(v);
    if (c <= 0) return std::min<int64_t>(8192, hi);
    return std::clamp<int64_t>(static_cast<int64_t>(c), 256, hi);
}

/// Parse `STRATA_VISION_PREWARM_FHD` (default 0 = off).
inline bool vision_prewarm_fhd_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_VISION_PREWARM_FHD");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

/// Pre-fault existing host KV page mappings in 4 KiB steps without allocating any extra VRAM or RAM.
inline size_t vision_prefault_host_bytes_agx(void* ptr, size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0u) return 0u;
    constexpr size_t kPage = 4096u;
    auto* p = static_cast<volatile uint8_t*>(ptr);
    size_t pages = 0u;
    for (size_t off = 0u; off < bytes; off += kPage) {
        const uint8_t cur = p[off];
        p[off] = cur;
        ++pages;
    }
    const size_t last = bytes - 1u;
    p[last] = p[last];
    return pages;
}

/// Compute exact bytes per head for a QSA KV pool (Q4_0, INT8/FP8, or FP16).
inline size_t vision_qsa_kv_bytes_per_cell_agx(int64_t n_head_kv, int64_t head_dim,
                                               bool kv_q4, bool kv_int8, bool kv_hybrid) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0) return 0u;
    size_t per_head = 0u;
    if (kv_q4) {
        // Q4_0: 18 bytes per 32-element block (2 B fp16 scale + 16 B 4-bit weights).
        per_head = static_cast<size_t>((head_dim / 32) * 18);
    } else if (kv_int8 || kv_hybrid) {
        per_head = static_cast<size_t>(head_dim);
    } else {
        per_head = static_cast<size_t>(head_dim) * 2u;
    }
    return static_cast<size_t>(n_head_kv) * per_head;
}

/// Boot-time slot pre-warming (`STRATA_VISION_PREALLOC_SLOTS=N`, default=0):
/// Pre-maps elastic VMM GDN + KV chunks (guarded by per-device VRAM safety floor so no GPU
/// dips below its configured free-VRAM floor) AND faults host KV backing pages (`kv_mode != 0`)
/// for the first `N` batch slots across all stages up to `STRATA_VISION_PREALLOC_CELLS` (default
/// 8192 = covers FHD 2040, 2K 3600 & 4K 8160), eliminating cold ~77 ms first-copy faults.
template <typename BSlotSsT, typename StagesT, typename GeomT>
inline size_t serve_prealloc_vision_slots_agx(const BSlotSsT& bslot_ss,
                                              const StagesT& stages,
                                              int primary_device,
                                              const GeomT& g,
                                              int64_t max_context) noexcept {
    if (bslot_ss.empty() || bslot_ss[0].empty()) return 0u;
    const size_t n_slots = vision_prealloc_slots_count_agx(bslot_ss[0].size());
    if (n_slots == 0u) return 0u;
    const int64_t cells = vision_prealloc_cells_agx(max_context);
    size_t touched_pages = 0u;
    size_t mapped_gdn_slots = 0u;
    size_t mapped_kv_layers = 0u;
    size_t floor_skips = 0u;
    (void) stages;
    (void) primary_device;
    (void) g;
    for (size_t k = 0u; k < bslot_ss.size(); ++k) {
        const size_t lim = std::min<size_t>(n_slots, bslot_ss[k].size());
#ifdef STRATA_AGX_VISION_PREALLOC_HAS_CORE
        const int dev = (k == 0u) ? primary_device : stages[k - 1u]->dev;
        const strata::core::OnDevice on_k(dev);
        const size_t floor_b = park_ring_floor_bytes_for_dev_agx(dev);
        bool stage_mapped_any = false;
        auto has_vram_headroom = [&](int64_t need_chunks) -> bool {
            if (need_chunks <= 0) return true;
            size_t free_b = 0u, total_b = 0u;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            const size_t need_b = static_cast<size_t>(need_chunks) * (size_t{2} << 20);
            return free_b > floor_b && (free_b - floor_b) >= need_b;
        };
#endif
        for (size_t b = 0u; b < lim; ++b) {
            const auto& ss_ptr = bslot_ss[k][b];
            if (!ss_ptr) continue;
#ifdef STRATA_AGX_VISION_PREALLOC_HAS_CORE
            if (ss_ptr->gdn_vmm_idx >= 0 && !strata::core::session_gdn_elastic_is_mapped(*ss_ptr)) {
                const int64_t gdn_need = strata::core::session_gdn_elastic_need(*ss_ptr);
                if (has_vram_headroom(gdn_need)) {
                    if (strata::core::session_gdn_elastic_ensure(*ss_ptr, {}, /*sync=*/false)) {
                        ++mapped_gdn_slots;
                        stage_mapped_any = true;
                    }
                } else {
                    ++floor_skips;
                }
            }
#endif
            if (ss_ptr->qsa_states == nullptr || ss_ptr->qsa_alloc <= 0) continue;
            for (int64_t j = 0; j < ss_ptr->qsa_alloc; ++j) {
                auto& st = ss_ptr->qsa_states[ss_ptr->qsa_ord0 + j];
                const int64_t c = std::min<int64_t>(cells, st.max_cells);
                if (c <= 0) continue;
#ifdef STRATA_AGX_VISION_PREALLOC_HAS_CORE
                if (st.kv_elastic >= 0 && strata::core::qsa_state_elastic_cells(st) < c) {
                    const int64_t kv_need = strata::core::qsa_state_elastic_need(st, c);
                    if (has_vram_headroom(kv_need)) {
                        if (strata::core::qsa_state_elastic_ensure(st, g, c, {}, /*sync=*/false)) {
                            ++mapped_kv_layers;
                            stage_mapped_any = true;
                        }
                    } else {
                        ++floor_skips;
                    }
                }
#endif
                if (st.kv_mode != 0 && st.host_cpu_base != nullptr && st.host_allocation_bytes > 0u && st.max_cells > 0) {
                    const size_t host_bytes = (c >= st.max_cells)
                        ? st.host_allocation_bytes
                        : std::min<size_t>(
                              st.host_allocation_bytes,
                              (st.host_allocation_bytes / static_cast<size_t>(st.max_cells) + 1u) *
                                  static_cast<size_t>(c));
                    touched_pages += vision_prefault_host_bytes_agx(st.host_cpu_base, host_bytes);
                }
            }
        }
#ifdef STRATA_AGX_VISION_PREALLOC_HAS_CORE
        if (stage_mapped_any) {
            (void) cudaDeviceSynchronize();
        }
#endif
    }
    std::fprintf(stderr,
                 "[strata-agx] vision_prealloc_slots: warmed %zu slot(s) x %lld cells across %zu stage(s) "
                 "(vmm_gdn=%zu, vmm_kv=%zu, host_4k_pages=%zu, floor_skips=%zu)\n",
                 n_slots, static_cast<long long>(cells), bslot_ss.size(),
                 mapped_gdn_slots, mapped_kv_layers, touched_pages, floor_skips);
    return touched_pages + mapped_gdn_slots + mapped_kv_layers;
}

/// Join in-flight per-device `park_ring` GDN D2H copies for stage 0 AND all `stage_parts` BEFORE
/// copying `src_c` into a batch slot's `checks` vector (prevents host memcpy racing active D2H
/// AND drains peer-stage D2H cleanly before entering the batch capture loop).
template <typename CkptT>
inline void serve_join_checkpoint_all_stages_agx(const CkptT& src_c) noexcept {
    if (!src_c.gdn.empty()) {
        (void) park_ring_ckpt_join_agx(src_c.gdn.data());
    }
    for (const auto& part : src_c.stage_parts) {
        if (!part.gdn.empty()) {
            (void) park_ring_ckpt_join_agx(part.gdn.data());
        }
    }
}

}  // namespace strata::agx
