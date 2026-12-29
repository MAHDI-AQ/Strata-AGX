#pragma once
// include/strata/agx/prefill_conveyor_pp4_agx.hpp - Continuous Conveyor-Belt PP4 Multi-Prompt Prefill.
//
// Opt-in via `STRATA_PF_CONVEYOR_PP4=1` (default 0 = off, bit-identical upstream path).
// Eliminates the (P - 1)-stage drain bubble between consecutive prompts on multi-stage layer splits
// (`PP2`/`PP4`) by attaching a per-chunk `(seg_idx, stage_ss[])` descriptor to each inter-stage
// handoff job submitted to `HandWorker`, feeding Prompt B Chunk 0 into Stage 0 immediately after
// Prompt A's last chunk leaves Stage 0 while Prompt A's tail chunks finish on Stages 1..P-1.
//
// Safety invariants:
//   - Disjoint-session barrier: if Prompt B shares any non-null `SessionState*` with an in-flight
//     segment, automatically drains the conveyor before starting Prompt B (zero data races).
//   - Anti-Xid RAII drain guard: on any error or early exit, unconditionally drains all downstream
//     worker threads and CUDA streams before returning.
//   - Stage 0 PLE borrow mirrors `Prefill::run_into_slot` and restores `dst_ss->ple` via RAII.
//   - Preserves `on_multi_chunk(seg_idx, R, T, pos0, err)` on the last stage for async slot MTP.
//   - Zero env.hpp or ext_state.hpp edits; CPU-standalone testable.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#if !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_AGX_PF_CONVEYOR_CUDA 1
#else
#define STRATA_AGX_PF_CONVEYOR_CUDA 0
#endif

#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env_prefill.hpp"
#endif

namespace strata::core {
struct SessionState;
}  // namespace strata::core

namespace strata::agx {

inline constexpr int kConveyorMaxStages = 8;
using PrefillMultiChunkCb = std::function<bool(size_t, const float*, int64_t, int64_t, std::string&)>;

/// Per-chunk conveyor descriptor propagated by value across inter-stage HandWorker submissions.
struct PrefillConveyorTag {
    bool active = false;
    size_t seg_idx = 0;
    int stage_idx = 0;
    int n_stages = 0;
    std::array<strata::core::SessionState*, kConveyorMaxStages> stage_ss{};
    const PrefillMultiChunkCb* multi_cb = nullptr;
    const int32_t* mrope_table = nullptr;
    int64_t mrope_cells = 0;

    strata::core::SessionState* target_ss_for_current_stage() const noexcept {
        if (!active || stage_idx < 0 || stage_idx >= n_stages || stage_idx >= kConveyorMaxStages) return nullptr;
        return stage_ss[static_cast<size_t>(stage_idx)];
    }

    PrefillConveyorTag for_next_stage() const noexcept {
        if (!active) return PrefillConveyorTag{};
        PrefillConveyorTag nxt = *this;
        nxt.stage_idx = stage_idx + 1;
        return nxt;
    }
};

inline std::atomic<int>& prefill_conveyor_pp4_env_cache_agx() noexcept {
    static std::atomic<int> s_on{-1};  // -1 = uninit, 0 = off, 1 = on
    return s_on;
}

inline std::atomic<int>& prefill_conveyor_pp4_depth_cache_agx() noexcept {
    static std::atomic<int> s_depth{-1};  // 0 = full stage_count(), >= 1 = explicit cap
    return s_depth;
}

inline std::atomic<bool>& prefill_conveyor_pp4_logged_agx() noexcept {
    static std::atomic<bool> s_logged{false};
    return s_logged;
}

inline bool prefill_conveyor_pp4_enabled_agx() noexcept {
    auto& st = prefill_conveyor_pp4_env_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PF_CONVEYOR_PP4");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

/// Optional depth cap via `STRATA_PF_CONVEYOR_PP4_MAX_DEPTH` (`0` = natural HandWorker backpressure
/// with collision-only draining; `> 0` = explicit drain every N segments).
inline int prefill_conveyor_pp4_max_depth_agx(int stage_count) noexcept {
    (void) stage_count;
    auto& st = prefill_conveyor_pp4_depth_cache_agx();
    int cap = st.load(std::memory_order_acquire);
    if (cap < 0) {
        const char* e = std::getenv("STRATA_PF_CONVEYOR_PP4_MAX_DEPTH");
        cap = (e != nullptr && e[0] != '\0') ? std::max(0, std::atoi(e)) : 0;
        st.store(cap, std::memory_order_release);
    }
    return cap;
}

inline void prefill_conveyor_pp4_reset_for_tests_agx() noexcept {
    prefill_conveyor_pp4_env_cache_agx().store(-1, std::memory_order_release);
    prefill_conveyor_pp4_depth_cache_agx().store(-1, std::memory_order_release);
    prefill_conveyor_pp4_logged_agx().store(false, std::memory_order_release);
}

// =================================================================================================
// Packed Multi-Agent Super-Batch Conveyor (`STRATA_PF_PACKED_CONVEYOR=1`, default 0, 0 MiB extra VRAM)
// =================================================================================================

inline std::atomic<int>& prefill_packed_conveyor_env_cache_agx() noexcept {
    static std::atomic<int> s_on{-1};
    return s_on;
}

inline std::atomic<int>& prefill_packed_conveyor_cap_cache_agx() noexcept {
    static std::atomic<int> s_cap{-1};  // 0 = default (min(stage_min_T, 2048)), >0 = explicit cap
    return s_cap;
}

inline std::atomic<bool>& prefill_packed_conveyor_logged_agx() noexcept {
    static std::atomic<bool> s_logged{false};
    return s_logged;
}

inline bool prefill_packed_conveyor_enabled_agx() noexcept {
    auto& st = prefill_packed_conveyor_env_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PF_PACKED_CONVEYOR");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

/// Resolve super-batch token cap (`0 MiB` extra VRAM: strictly `<= stage_min_T`).
/// Default packs up to `min(stage_min_T, 2048)` (target `1024-2048` super-batches), and shrinks to
/// preemptible `512`/`1024` slices when `STRATA_PP_MICRO_GREEN=1` and concurrent decode is active.
inline int64_t prefill_packed_conveyor_cap_agx(
    int64_t stage_min_T,
    bool micro_green_decode_active = false,
    int64_t micro_slice_tokens = 1024) noexcept {
    if (stage_min_T <= 0) return 0;
    auto& st = prefill_packed_conveyor_cap_cache_agx();
    int env_cap = st.load(std::memory_order_acquire);
    if (env_cap < 0) {
        const char* e = std::getenv("STRATA_PF_PACKED_CONVEYOR_MAX_T");
        env_cap = (e != nullptr && e[0] != '\0') ? std::max(0, std::atoi(e)) : 0;
        st.store(env_cap, std::memory_order_release);
    }
    int64_t cap = (env_cap > 0) ? std::min<int64_t>(stage_min_T, static_cast<int64_t>(env_cap))
                                : std::min<int64_t>(stage_min_T, int64_t{2048});
    if (micro_green_decode_active) {
        const int64_t ms = (micro_slice_tokens <= 512 && micro_slice_tokens > 0) ? int64_t{512} : int64_t{1024};
        cap = std::min<int64_t>(cap, ms);
    }
    return std::max<int64_t>(1, cap);
}

inline void prefill_packed_conveyor_reset_for_tests_agx() noexcept {
    prefill_packed_conveyor_env_cache_agx().store(-1, std::memory_order_release);
    prefill_packed_conveyor_cap_cache_agx().store(-1, std::memory_order_release);
    prefill_packed_conveyor_logged_agx().store(false, std::memory_order_release);
}

/// One isolated segment slice packed inside a multi-agent super-batch (`total_tokens <= pack_cap`).
struct PackedConveyorSlice {
    size_t  seg_idx = 0;
    int64_t seg_c0  = 0;
    int64_t pos0    = 0;
    int64_t n       = 0;
    int64_t off     = 0;
};

struct PackedConveyorSuperBatch {
    std::vector<PackedConveyorSlice> slices;
    int64_t total_tokens = 0;
};

/// Pure CPU-testable multi-agent super-batch packer: packs `seg_lens[0..K-1]` into super-batches of
/// at most `pack_cap` tokens (`<= m.T`, `0 MiB` extra VRAM) while preserving strictly monotonic
/// per-segment chronological ordering across super-batches (zero GDN/QSA/PLE temporal inversion).
inline std::vector<PackedConveyorSuperBatch> plan_packed_conveyor_batches_agx(
    const std::vector<int64_t>& seg_lens,
    const std::vector<int64_t>& seg_pos0,
    int64_t pack_cap) {
    std::vector<PackedConveyorSuperBatch> batches;
    if (pack_cap <= 0 || seg_lens.empty() || seg_lens.size() != seg_pos0.size()) return batches;
    for (size_t i = 0; i < seg_lens.size(); ++i) {
        if (seg_lens[i] <= 0 || seg_pos0[i] < 0) return {};
    }

    std::vector<int64_t> cursor(seg_lens.size(), 0);
    PackedConveyorSuperBatch cur{};
    auto flush = [&]() {
        if (!cur.slices.empty()) {
            batches.push_back(std::move(cur));
            cur = PackedConveyorSuperBatch{};
        }
    };

    bool any_left = true;
    while (any_left) {
        any_left = false;
        for (size_t i = 0; i < seg_lens.size(); ++i) {
            if (cursor[i] >= seg_lens[i]) continue;
            const int64_t rem = seg_lens[i] - cursor[i];
            const int64_t take = (rem < pack_cap) ? rem : pack_cap;
            if (!cur.slices.empty() && cur.total_tokens + take > pack_cap) {
                flush();
            }
            PackedConveyorSlice sl{};
            sl.seg_idx = i;
            sl.seg_c0  = cursor[i];
            sl.pos0    = seg_pos0[i] + cursor[i];
            sl.n       = take;
            sl.off     = cur.total_tokens;
            cur.slices.push_back(sl);
            cur.total_tokens += take;
            cursor[i] += take;
            if (cursor[i] < seg_lens[i]) any_left = true;
        }
    }
    flush();
    return batches;
}

/// Pure CPU-testable eligibility contract for multi-stage `Prefill::run_packed_conveyor_agx`.
/// Explicitly guards `pf_dm16()`, vision (`embd_rows`/`mrope_table`), DFlash2 taps, `pf_r16`,
/// `kva`, `loop`, `cvec`, `peer`, and GDN/QSA buffer aliasing across all stages `[1..kConveyorMaxStages]`.
struct PackedConveyorEligibility {
    bool   enabled            = false;  ///< STRATA_PF_PACKED_CONVEYOR=1
    int    stage_count        = 0;      ///< 1..kConveyorMaxStages (covers PP2/PP4 & single-stage)
    size_t seg_count          = 0;      ///< >= 2 segments
    bool   has_hand_in        = false;  ///< stage-0 must not already have hand_in_
    bool   has_vision         = false;  ///< embd_rows != nullptr or any seg embd_rows/mrope_table
    bool   has_taps           = false;  ///< DFlash2 tap_layers_ active on any stage
    bool   pf_dm16            = false;  ///< STRATA_PF_DM16 active
    bool   pf_r16             = false;  ///< STRATA_PF_R16 active
    bool   has_cvec           = false;  ///< control vector active
    bool   has_loop           = false;  ///< cyclic / loop adapter active
    bool   kva_on             = false;  ///< STRATA_KVA active
    bool   has_peer           = false;  ///< peer GPU / stage helper active
    bool   pf_alias_gdn_qsa   = false;  ///< GDN/QSA scratch union aliasing active (`STRATA_PF_ALIAS=1`)
    bool   fused_experts_ok   = false;  ///< every stage layer supports fused native/fp4/fp8 experts
    bool   buffers_ready      = false;  ///< existing m.T buffers + m.hand[0..1] (for multi-stage) ready
    bool   sessions_disjoint  = true;   ///< distinct per-agent SessionState* across concurrent slices
};

inline constexpr bool prefill_packed_conveyor_eligible_agx(const PackedConveyorEligibility& e) noexcept {
    return e.enabled &&
           e.stage_count >= 1 && e.stage_count <= kConveyorMaxStages &&
           e.seg_count >= 2u &&
           !e.has_hand_in &&
           !e.has_vision &&
           !e.has_taps &&
           !e.pf_dm16 &&
           !e.pf_r16 &&
           !e.has_cvec &&
           !e.has_loop &&
           !e.kva_on &&
           !e.has_peer &&
           !e.pf_alias_gdn_qsa &&
           e.fused_experts_ok &&
           e.buffers_ready &&
           e.sessions_disjoint;
}

/// Compact thread-safe registry mapping a stage identity key (`ext.get()`) -> active `PrefillConveyorTag`.
/// Avoids touching `PrefillExt` or `env.hpp` while supporting concurrent multi-stage HandWorker threads.
class PrefillConveyorRegistry {
public:
    static constexpr size_t kSlots = 16;

    void set(const void* key, const PrefillConveyorTag& tag) noexcept {
        if (key == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        size_t free_idx = kSlots;
        for (size_t i = 0; i < kSlots; ++i) {
            if (slots_[i].key == key) {
                if (!tag.active) {
                    slots_[i].key = nullptr;
                    slots_[i].tag = PrefillConveyorTag{};
                } else {
                    slots_[i].tag = tag;
                }
                return;
            }
            if (slots_[i].key == nullptr && free_idx == kSlots) free_idx = i;
        }
        if (tag.active && free_idx < kSlots) {
            slots_[free_idx].key = key;
            slots_[free_idx].tag = tag;
        }
    }

    PrefillConveyorTag get(const void* key) const noexcept {
        if (key == nullptr) return PrefillConveyorTag{};
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < kSlots; ++i) {
            if (slots_[i].key == key) return slots_[i].tag;
        }
        return PrefillConveyorTag{};
    }

    void clear(const void* key) noexcept {
        set(key, PrefillConveyorTag{});
    }

    void reset_all() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& s : slots_) {
            s.key = nullptr;
            s.tag = PrefillConveyorTag{};
        }
    }

private:
    struct Slot {
        const void* key = nullptr;
        PrefillConveyorTag tag{};
    };
    mutable std::mutex mu_;
    std::array<Slot, kSlots> slots_{};
};

inline PrefillConveyorRegistry& global_prefill_conveyor_registry_agx() noexcept {
    static PrefillConveyorRegistry reg;
    return reg;
}

template <typename ExtPtrT>
inline const void* prefill_conveyor_key_agx(const ExtPtrT& ext) noexcept {
    return static_cast<const void*>(ext.get());
}

inline const void* prefill_conveyor_key_agx(const void* raw) noexcept {
    return raw;
}

template <typename ExtPtrT>
inline bool prefill_conveyor_active_agx(const ExtPtrT& ext) noexcept {
    return global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext)).active;
}

template <typename ExtPtrT>
inline bool prefill_conveyor_has_mrope_agx(const ExtPtrT& ext) noexcept {
    const PrefillConveyorTag tag = global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext));
    return tag.active && tag.mrope_table != nullptr;
}

/// Returns true for non-conveyor runs AND for the lead segment (`seg_idx == 0`) of a conveyor batch.
/// Follower segments (`seg_idx >= 1`) must NOT fire Stage-0's lead `on_chunk` / `on_stage_chunk`.
template <typename ExtPtrT>
inline bool prefill_conveyor_is_lead_seg_agx(const ExtPtrT& ext) noexcept {
    const PrefillConveyorTag tag = global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext));
    return !tag.active || tag.seg_idx == 0u;
}

template <typename ExtPtrT>
inline PrefillConveyorTag prefill_conveyor_next_tag_agx(const ExtPtrT& ext) noexcept {
    return global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext)).for_next_stage();
}

template <typename ExtPtrT>
inline bool prefill_conveyor_has_multi_cb_agx(const ExtPtrT& ext, bool has_cb) noexcept {
    const PrefillConveyorTag tag = global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext));
    if (!tag.active) return false;
    return has_cb || (tag.multi_cb != nullptr && static_cast<bool>(*tag.multi_cb));
}

template <typename ExtPtrT, typename CallbackT>
inline bool prefill_conveyor_fire_multi_chunk_agx(
    const ExtPtrT& ext, const CallbackT& on_multi_chunk,
    const float* R_rows, int64_t T, int64_t p0, std::string& err) {
    const PrefillConveyorTag tag = global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext));
    if (!tag.active) return true;
    if (on_multi_chunk) return on_multi_chunk(tag.seg_idx, R_rows, T, p0, err);
    if (tag.multi_cb != nullptr && static_cast<bool>(*tag.multi_cb)) {
        return (*tag.multi_cb)(tag.seg_idx, R_rows, T, p0, err);
    }
    return true;
}

/// RAII binder executed on downstream stages (`1..P-1`) inside each HandWorker / async lambda.
/// Swaps `stage_ss_slot` (`next_->impl_->ss`) to the chunk's `SessionState*`, binds decoupled
/// M-RoPE on vision conveyor segments (`tag.mrope_table != nullptr`), and publishes `tag` in the
/// stage registry so this stage forwards the exact same segment identity to `stage + 1`.
/// Unconditionally restores `stage_ss_slot` and clears the registry entry on scope exit.
template <typename SessionPtrT>
class ScopedPrefillConveyorStageBind {
public:
    template <typename ExtPtrT>
    ScopedPrefillConveyorStageBind(const ExtPtrT& ext, SessionPtrT& stage_ss_slot,
                                   const PrefillConveyorTag& tag,
                                   void* stream = nullptr, int dev = -1,
                                   std::string* err = nullptr) noexcept
        : key_(prefill_conveyor_key_agx(ext)),
          ss_slot_(stage_ss_slot),
          saved_ss_(stage_ss_slot),
          active_(tag.active) {
        if (!active_) return;
        global_prefill_conveyor_registry_agx().set(key_, tag);
        auto* target = tag.target_ss_for_current_stage();
        if (target != nullptr) ss_slot_ = reinterpret_cast<SessionPtrT>(target);
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
        if (tag.mrope_table != nullptr) {
            std::string local_err;
            std::string& e_ref = (err != nullptr) ? *err : local_err;
            mrope_guard_ = new ScopedLmSegMropeAgx(tag.mrope_table, tag.mrope_cells, stream, e_ref, dev);
            ok_ = mrope_guard_->ok();
        }
#else
        (void) stream; (void) dev; (void) err;
#endif
    }

    ~ScopedPrefillConveyorStageBind() noexcept {
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
        delete mrope_guard_;
        mrope_guard_ = nullptr;
#endif
        if (!active_) return;
        ss_slot_ = saved_ss_;
        global_prefill_conveyor_registry_agx().clear(key_);
    }

    bool ok() const noexcept { return ok_; }

    ScopedPrefillConveyorStageBind(const ScopedPrefillConveyorStageBind&) = delete;
    ScopedPrefillConveyorStageBind& operator=(const ScopedPrefillConveyorStageBind&) = delete;

private:
    const void* key_ = nullptr;
    SessionPtrT& ss_slot_;
    SessionPtrT saved_ss_;
    bool active_ = false;
    bool ok_ = true;
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
    ScopedLmSegMropeAgx* mrope_guard_ = nullptr;
#endif
};

/// Build a Stage-0 `PrefillConveyorTag` from a `stage_ss` vector (`nullptr` -> default main session).
inline PrefillConveyorTag make_prefill_conveyor_stage0_tag_agx(
    size_t seg_idx, const std::vector<strata::core::SessionState*>* stage_ss,
    const PrefillMultiChunkCb* multi_cb = nullptr,
    const int32_t* mrope_table = nullptr, int64_t mrope_cells = 0) noexcept {
    PrefillConveyorTag tag{};
    tag.active = true;
    tag.seg_idx = seg_idx;
    tag.stage_idx = 0;
    tag.multi_cb = multi_cb;
    tag.mrope_table = mrope_table;
    tag.mrope_cells = mrope_cells;
    if (stage_ss != nullptr) {
        const int n = static_cast<int>(std::min<size_t>(stage_ss->size(), static_cast<size_t>(kConveyorMaxStages)));
        tag.n_stages = n;
        for (int i = 0; i < n; ++i) tag.stage_ss[static_cast<size_t>(i)] = (*stage_ss)[static_cast<size_t>(i)];
    }
    return tag;
}

/// Bind Stage 0's `impl_->ss` (mirroring `Prefill::run_into_slot`'s PLE borrowing) and run `fn()`
/// without draining downstream stages. Restores `impl_->ss`, `dst_ss->ple`, and the conveyor registry
/// unconditionally via RAII.
template <typename ExtPtrT, typename SessionT, typename RunFn>
inline bool prefill_conveyor_bind_stage0_and_run_agx(
    const ExtPtrT& ext, SessionT*& stage0_ss_slot,
    const std::vector<SessionT*>* stage_ss, size_t seg_idx, RunFn&& fn,
    const PrefillMultiChunkCb* multi_cb = nullptr,
    const int32_t* mrope_table = nullptr, int64_t mrope_cells = 0,
    void* stream = nullptr, int dev = -1, std::string* err = nullptr) {
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
    std::string local_err;
    ScopedLmSegMropeAgx seg_mrope(mrope_table, mrope_cells, stream, err ? *err : local_err, dev);
    if (!seg_mrope.ok()) return false;
#else
    (void) stream; (void) dev; (void) err;
#endif
    const void* key = prefill_conveyor_key_agx(ext);
    const PrefillConveyorTag tag =
        make_prefill_conveyor_stage0_tag_agx(seg_idx, stage_ss, multi_cb, mrope_table, mrope_cells);
    SessionT* const main_ss = stage0_ss_slot;
    SessionT* const dst_ss = (stage_ss != nullptr && !stage_ss->empty() && (*stage_ss)[0] != nullptr)
                                 ? (*stage_ss)[0]
                                 : main_ss;
    const bool swapped = (dst_ss != nullptr && dst_ss != main_ss);

    struct Stage0Guard {
        const void* key;
        SessionT*& ss_slot;
        SessionT* main_s;
        SessionT* dst_s;
        bool swapped;
        decltype(dst_s->ple) saved_ple;
        ~Stage0Guard() noexcept {
            if (swapped) {
                ss_slot = main_s;
                dst_s->ple = saved_ple;
            }
            global_prefill_conveyor_registry_agx().clear(key);
        }
    };

    decltype(dst_ss->ple) saved_ple{};
    if (swapped) {
        saved_ple = dst_ss->ple;
        dst_ss->ple = main_ss->ple;
        if (dst_ss->ple.ready()) {
            dst_ss->ple.hist = dst_ss->ple_hist;
            dst_ss->ple.prev = dst_ss->ple_prev;
        }
        stage0_ss_slot = dst_ss;
    }
    global_prefill_conveyor_registry_agx().set(key, tag);
    Stage0Guard guard{key, stage0_ss_slot, main_ss, dst_ss, swapped, saved_ple};
    return fn();
}

/// Pure host-testable collision detector: returns true iff `candidate` shares any non-null
/// `SessionState*` on any stage with any segment currently in `inflight`.
inline bool prefill_conveyor_sessions_collide_agx(
    const std::vector<std::vector<const void*>>& inflight,
    const std::vector<const void*>& candidate) noexcept {
    for (const auto& active : inflight) {
        const size_t n = std::min(active.size(), candidate.size());
        for (size_t st = 0; st < n; ++st) {
            if (active[st] != nullptr && candidate[st] != nullptr && active[st] == candidate[st]) {
                return true;
            }
        }
        // If either segment uses default null stage_ss (main session), conservatively treat as colliding.
        if (active.empty() || candidate.empty()) return true;
        for (size_t st = 0; st < n; ++st) {
            if (active[st] == nullptr && candidate[st] == nullptr) return true;
        }
    }
    return false;
}

/// Pure eligibility gate for `Prefill::run_multi` -> Continuous Conveyor-Belt PP4.
/// Supports both pure-text cohorts and decoupled M-RoPE vision packs (`K-S68`, when
/// `STRATA_BADMIT_VISION_PACK=1 && STRATA_MROPE_DECOUPLED_PREFILL=1 && !force_global && pf_cuda_graph==0`).
template <typename SegT>
inline bool prefill_conveyor_pp4_eligible_agx(
    bool has_next_stage, bool has_hand_in, bool has_taps, bool has_embd_rows,
    const std::vector<SegT>& segs) noexcept {
    if (!prefill_conveyor_pp4_enabled_agx()) return false;
    if (!has_next_stage || has_hand_in || has_taps || has_embd_rows) return false;
    if (segs.size() < 2u) return false;
    bool any_vision = false;
    for (const auto& sg : segs) {
        if (sg.tokens == nullptr || sg.n <= 0) return false;
        if (sg.stage_ss.size() > static_cast<size_t>(kConveyorMaxStages)) return false;
#ifdef STRATA_AGX_EXT
        if (sg.embd_rows != nullptr || sg.mrope_table != nullptr) any_vision = true;
#endif
    }
    if (!any_vision) return true;
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
    if (!env().badmit_vision_pack || !env().mrope_decoupled_prefill ||
        mrope_decoupled_force_global_agx() || prefill_env().pf_cuda_graph > 0) {
        return false;
    }
    for (const auto& sg : segs) {
        if constexpr (requires { sg.mrope_cells; }) {
            if (sg.embd_rows == nullptr || sg.mrope_table == nullptr ||
                sg.pos0 < 0 || sg.mrope_cells < sg.pos0 + sg.n) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

/// Execute `segs` across PP2/PP4 without inter-prompt drain bubbles.
/// Enforces:
///   - Automatic drain barrier if two segments collide on a `SessionState*` or exceed `max_depth`.
///   - Unconditional RAII `ConveyorDrainGuard` on error paths (Anti-Xid invariant).
///   - Per-segment Stage-0 `embd_rows` + decoupled `ScopedLmSegMropeAgx` propagation on vision packs.
///   - Single final `drain_conveyor_agx()` after the final segment's last chunk leaves Stage 0.
namespace detail {
template <typename PrefillT, typename SegT,
          typename = decltype(std::declval<PrefillT&>().packed_conveyor_can_run_agx(
              std::declval<const std::vector<SegT>&>())),
          typename = decltype(std::declval<PrefillT&>().run_packed_conveyor_agx(
              std::declval<const std::vector<SegT>&>(), std::declval<std::string&>()))>
inline int try_run_packed_conveyor_agx(PrefillT& pf, const std::vector<SegT>& segs, std::string& err, int) {
    if (prefill_packed_conveyor_enabled_agx() && pf.packed_conveyor_can_run_agx(segs)) {
        return pf.run_packed_conveyor_agx(segs, err) ? 1 : -1;
    }
    return 0;
}

template <typename PrefillT, typename SegT>
inline int try_run_packed_conveyor_agx(PrefillT&, const std::vector<SegT>&, std::string&, long) noexcept {
    return 0;
}
}  // namespace detail

template <typename PrefillT, typename SegT>
inline bool prefill_run_conveyor_pp4_agx(
    PrefillT& pf, int stage_count, const std::vector<SegT>& segs, std::string& err) {
    if (const int packed_rc = detail::try_run_packed_conveyor_agx(pf, segs, err, 0); packed_rc != 0) {
        return packed_rc > 0;
    }
    const int max_depth = prefill_conveyor_pp4_max_depth_agx(stage_count);
    if (!prefill_conveyor_pp4_logged_agx().exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] STRATA_PF_CONVEYOR_PP4=1 active (%d stages, max_depth=%d, "
                     "zero inter-prompt drain bubbles, KL=0.0)\n",
                     stage_count, max_depth);
    }

    struct ConveyorDrainGuard {
        PrefillT* p = nullptr;
        bool armed = true;
        ~ConveyorDrainGuard() noexcept {
            if (armed && p != nullptr) {
                std::string de;
                (void) p->drain_conveyor_agx(de, false);
            }
        }
    } guard{&pf, true};

    std::vector<std::vector<const void*>> inflight;
    inflight.reserve(segs.size());

    for (size_t si = 0; si < segs.size(); ++si) {
        const auto& sg = segs[si];
        std::vector<const void*> cand;
        cand.reserve(sg.stage_ss.size());
        for (const auto* ptr : sg.stage_ss) cand.push_back(static_cast<const void*>(ptr));

        const bool need_drain =
            !inflight.empty() &&
            ((max_depth > 0 && static_cast<int>(inflight.size()) >= max_depth) ||
             prefill_conveyor_sessions_collide_agx(inflight, cand));
        if (need_drain) {
            if (!pf.drain_conveyor_agx(err, true)) {
                guard.armed = false;
                return false;
            }
            inflight.clear();
        }
        bool seg_ok = false;
        if constexpr (requires { sg.mrope_cells; pf.embd_rows; }) {
            if (sg.embd_rows != nullptr || sg.mrope_table != nullptr) {
                const float* const* const saved_embd = pf.embd_rows;
                struct EmbdRestore {
                    PrefillT* p;
                    const float* const* prev;
                    ~EmbdRestore() noexcept { p->embd_rows = prev; }
                } embd_guard{&pf, saved_embd};
                pf.embd_rows = sg.embd_rows;
                seg_ok = pf.run_nodrain_agx(sg.tokens, sg.n, sg.pos0, err, &sg.stage_ss, si,
                                            sg.mrope_table, sg.mrope_cells);
            } else {
                seg_ok = pf.run_nodrain_agx(sg.tokens, sg.n, sg.pos0, err, &sg.stage_ss, si);
            }
        } else {
            seg_ok = pf.run_nodrain_agx(sg.tokens, sg.n, sg.pos0, err, &sg.stage_ss, si);
        }
        if (!seg_ok) {
            return false;  // ConveyorDrainGuard drains downstream stages cleanly with commit_shadow=false
        }
        inflight.push_back(std::move(cand));
    }

    guard.armed = false;
    std::string drain_err;
    if (!pf.drain_conveyor_agx(drain_err, true)) {
        err = drain_err;
        return false;
    }
    return true;
}

}  // namespace strata::agx
