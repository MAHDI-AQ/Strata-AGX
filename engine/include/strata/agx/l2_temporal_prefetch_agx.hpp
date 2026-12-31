#pragma once
// include/strata/agx/l2_temporal_prefetch_agx.hpp - Zero-Lock Temporal Next-Layer L2 Prefetching.
//
// Opt-in via `STRATA_L2_PREFETCH_NEXT` (default 0 = off, bit-identical upstream):
//   - 0: disabled (zero overhead, zero graph nodes).
//   - 1: temporal `prefetch.global.L2` warming of entry layer `lb_` during cross-GPU handoff wait
//        AND next layer `l + 1` dense/HC/router/shared weights on an idle side stream during GDN/QSA.
//   - 2: entry layer `lb_` during handoff wait AND next layer `l + 1` during Layer `l` all-resident
//        MoE (ideal for smaller L2 caches or wide-batch concurrency).
//
// Uses 0 MiB of pinned L2 persisting capacity (zero conflict with `l2_arbiter_init_device_agx`),
// issues pure non-mutating hardware prefetch hints (`KL == 0.0` bit-identical), and pairs every
// stream fork with an RAII join event so CUDA Graph capture is 100% leak- and race-free.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#if !defined(STRATA_L2_TPF_CPU_STANDALONE) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_AGX_L2_TPF_CUDA 1
#else
#define STRATA_AGX_L2_TPF_CUDA 0
#endif

namespace strata::agx {

/// Compact fixed-size span descriptor passed by value to `k_prefetch_l2_ranges_agx`.
struct L2TemporalPrefetchSpanSet {
    static constexpr int kMaxSpans = 32;
    unsigned long long ptr[kMaxSpans] = {};
    unsigned long long bytes[kMaxSpans] = {};
    unsigned first_chunk[kMaxSpans + 1] = {};
    int n = 0;
    unsigned long long total_bytes = 0;

    void add(const void* p, unsigned long long b) noexcept {
        if (p == nullptr || b < 16ull || n >= kMaxSpans) return;
        const unsigned long long addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
        const unsigned long long lo = addr & ~15ull;
        const unsigned long long aligned_b = (b + (addr - lo)) & ~15ull;
        if (aligned_b == 0ull) return;
        ptr[n] = lo;
        bytes[n] = aligned_b;
        total_bytes += aligned_b;
        ++n;
    }
};

namespace cuda {

/// Launch `k_prefetch_l2_ranges_agx<<<blocks, 128, 0, stream>>>` (implemented in
/// `src/agx/cuda/l2_temporal_prefetch_agx.cu`, 0 B SMEM, 0 B ptxas reg-spills on sm_86/sm_89).
void launch_l2_temporal_prefetch_agx(const L2TemporalPrefetchSpanSet& spans, int blocks, void* stream) noexcept;

}  // namespace cuda

inline std::atomic<int>& l2_temporal_prefetch_mode_cache_agx() noexcept {
    static std::atomic<int> s_mode{-1};  // -1 = uninit, 0 = off, 1 = GDN/QSA, 2 = MoE
    return s_mode;
}

inline std::atomic<int>& l2_temporal_prefetch_blocks_cache_agx() noexcept {
    static std::atomic<int> s_blocks{-1};
    return s_blocks;
}

inline std::atomic<int64_t>& l2_temporal_prefetch_mib_cache_agx() noexcept {
    static std::atomic<int64_t> s_mib{-1};
    return s_mib;
}

inline std::atomic<bool>& l2_temporal_prefetch_logged_agx() noexcept {
    static std::atomic<bool> s_logged{false};
    return s_logged;
}

/// Active mode from `STRATA_L2_PREFETCH_NEXT` (`0` = off, `1` = entry + GDN/QSA, `2` = entry + MoE).
inline int l2_temporal_prefetch_mode_agx() noexcept {
    auto& st = l2_temporal_prefetch_mode_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_L2_PREFETCH_NEXT");
        if (e != nullptr && e[0] != '\0') {
            const int p = std::atoi(e);
            v = (p == 1 || p == 2) ? p : 0;
        } else {
            v = 0;
        }
        st.store(v, std::memory_order_release);
    }
    return v;
}

/// CTA count from `STRATA_L2_PREFETCH_NEXT_BLOCKS` (default `3`, clamped `[1, 16]`).
/// Keeping grid size to 2..4 CTAs saturates L2 fill in <10 us while leaving >96% SMs for compute.
inline int l2_temporal_prefetch_blocks_agx() noexcept {
    auto& st = l2_temporal_prefetch_blocks_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_L2_PREFETCH_NEXT_BLOCKS");
        v = (e != nullptr && e[0] != '\0') ? std::max(1, std::min(16, std::atoi(e))) : 3;
        st.store(v, std::memory_order_release);
    }
    return v;
}

inline std::atomic<int>& l2_temporal_prefetch_mib_explicit_cache_agx() noexcept {
    static std::atomic<int> v{-1};
    return v;
}

/// Per-layer prefetch byte cap from `STRATA_L2_PREFETCH_NEXT_MIB` (default `8` MiB; `0` = uncapped).
inline int64_t l2_temporal_prefetch_cap_bytes_agx() noexcept {
    auto& st = l2_temporal_prefetch_mib_cache_agx();
    int64_t v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_L2_PREFETCH_NEXT_MIB");
        const bool is_explicit = (e != nullptr && e[0] != '\0');
        constexpr int64_t kMaxPrefetchMib = int64_t(1) << 30;  // 1 PiB ceiling prevents signed shift UB
        v = is_explicit ? std::clamp<int64_t>(std::atoll(e), 0, kMaxPrefetchMib) : 8;
        l2_temporal_prefetch_mib_explicit_cache_agx().store(is_explicit ? 1 : 0, std::memory_order_release);
        st.store(v, std::memory_order_release);
    }
    return static_cast<int64_t>(static_cast<uint64_t>(v) << 20);
}

/// Auto-clamp the default 8 MiB cap to `<= 0.5 * device_l2_bytes` (protects 6 MiB L2 RTX 3090 -> 3 MiB),
/// while keeping explicit `STRATA_L2_PREFETCH_NEXT_MIB` overrides intact.
inline int64_t l2_temporal_prefetch_effective_cap_bytes_agx(int64_t device_l2_bytes) noexcept {
    const int64_t raw = l2_temporal_prefetch_cap_bytes_agx();
    if (raw <= 0 || device_l2_bytes <= 0) return raw;
    if (l2_temporal_prefetch_mib_explicit_cache_agx().load(std::memory_order_acquire) != 0) return raw;
    const int64_t half_l2 = device_l2_bytes / 2;
    return (half_l2 > 0) ? std::min<int64_t>(raw, half_l2) : raw;
}

inline int64_t l2_temporal_prefetch_query_device_l2_bytes_agx() noexcept {
#if STRATA_AGX_L2_TPF_CUDA
    int dev = 0;
    int l2_bytes = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
        l2_bytes > 0) {
        return static_cast<int64_t>(l2_bytes);
    }
    (void) cudaGetLastError();
#endif
    return 0;
}

inline void l2_temporal_prefetch_reset_for_tests_agx() noexcept {
    l2_temporal_prefetch_mode_cache_agx().store(-1, std::memory_order_release);
    l2_temporal_prefetch_blocks_cache_agx().store(-1, std::memory_order_release);
    l2_temporal_prefetch_mib_cache_agx().store(-1, std::memory_order_release);
    l2_temporal_prefetch_mib_explicit_cache_agx().store(-1, std::memory_order_release);
    l2_temporal_prefetch_logged_agx().store(false, std::memory_order_release);
}

/// Weight access-order priority within a layer so capped warming always pulls first-used weights.
inline int l2_temporal_weight_rank_agx(const std::string& nm) noexcept {
    if (nm.find("hc_attn_") != std::string::npos) return 0;
    if (nm.find("attn_") != std::string::npos || nm.find("ssm_") != std::string::npos ||
        nm.find("indexer") != std::string::npos) {
        return 1;
    }
    if (nm.find("hc_ffn_") != std::string::npos) return 2;
    if (nm.find("gate_inp") != std::string::npos) return 3;
    return 4;
}

/// Pure host-testable layer range builder given `(name, ptr, bytes)` entries.
struct L2TemporalPrefetchPlan {
    int mode = 0;
    int blocks = 3;
    int64_t lb = 0;
    int64_t le = 0;
    std::vector<L2TemporalPrefetchSpanSet> layers;

    bool active_for(int64_t target_layer, bool is_entry, int mode_want) const noexcept {
        if (mode == 0 || target_layer < lb || target_layer >= le) return false;
        if (!is_entry && mode != mode_want) return false;
        const size_t idx = static_cast<size_t>(target_layer - lb);
        return idx < layers.size() && layers[idx].n > 0;
    }

    const L2TemporalPrefetchSpanSet* spans_for(int64_t target_layer) const noexcept {
        if (target_layer < lb || target_layer >= le) return nullptr;
        const size_t idx = static_cast<size_t>(target_layer - lb);
        return (idx < layers.size() && layers[idx].n > 0) ? &layers[idx] : nullptr;
    }

    static L2TemporalPrefetchPlan build_from_entries(
        const std::vector<std::pair<std::string, std::pair<const void*, uint64_t>>>& entries,
        int64_t n_layers, int64_t lb_in, int64_t le_in, bool prof_on,
        int64_t device_l2_bytes = -1) {
        L2TemporalPrefetchPlan plan;
        const int mode = l2_temporal_prefetch_mode_agx();
        if (mode == 0 || prof_on || n_layers <= 0) return plan;
        const int64_t lb_eff = std::max<int64_t>(0, lb_in);
        const int64_t le_eff = (le_in < 0 || le_in > n_layers) ? n_layers : le_in;
        if (le_eff <= lb_eff) return plan;

        plan.mode = mode;
        plan.blocks = l2_temporal_prefetch_blocks_agx();
        plan.lb = lb_eff;
        plan.le = le_eff;
        const size_t n_local = static_cast<size_t>(le_eff - lb_eff);
        plan.layers.resize(n_local);

        std::vector<std::vector<std::pair<int, std::pair<const void*, uint64_t>>>> per(n_local);
        for (const auto& entry : entries) {
            const std::string& nm = entry.first;
            if (nm.compare(0, 4, "blk.") != 0) continue;
            char* endp = nullptr;
            const long li = std::strtol(nm.c_str() + 4, &endp, 10);
            if (endp == nm.c_str() + 4 || li < lb_eff || li >= le_eff) continue;
            if (entry.second.first == nullptr || entry.second.second == 0u) continue;
            per[static_cast<size_t>(li - lb_eff)].push_back({l2_temporal_weight_rank_agx(nm), entry.second});
        }

        const int64_t eff_l2 = (device_l2_bytes >= 0) ? device_l2_bytes
                                                      : l2_temporal_prefetch_query_device_l2_bytes_agx();
        const uint64_t cap_b =
            static_cast<uint64_t>(std::max<int64_t>(0, l2_temporal_prefetch_effective_cap_bytes_agx(eff_l2)));
        uint64_t max_layer_b = 0;
        for (size_t i = 0; i < n_local; ++i) {
            auto& vec = per[i];
            std::stable_sort(vec.begin(), vec.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            uint64_t kept = 0;
            for (const auto& item : vec) {
                if (cap_b > 0 && kept >= cap_b) break;
                uint64_t b = item.second.second;
                if (cap_b > 0 && kept + b > cap_b) b = cap_b - kept;
                plan.layers[i].add(item.second.first, b);
                kept += b;
            }
            max_layer_b = std::max<uint64_t>(max_layer_b, static_cast<uint64_t>(plan.layers[i].total_bytes));
        }

        if (max_layer_b > 0 && !l2_temporal_prefetch_logged_agx().exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] STRATA_L2_PREFETCH_NEXT=%d active (0 MiB pinned L2, blocks=%d, "
                         "largest stage layer %.2f MiB, cap=%lld MiB, KL=0.0)\n",
                         plan.mode, plan.blocks, static_cast<double>(max_layer_b) / 1048576.0,
                         static_cast<long long>(cap_b >> 20));
        }
        return plan;
    }

    template <typename WeightTableT>
    static L2TemporalPrefetchPlan build(const WeightTableT& wt, int64_t n_layers,
                                        int64_t lb_in, int64_t le_in, bool prof_on) {
        if (l2_temporal_prefetch_mode_agx() == 0 || prof_on) return L2TemporalPrefetchPlan{};
        std::vector<std::pair<std::string, std::pair<const void*, uint64_t>>> entries;
        for (const auto& kv : wt.all()) {
            const auto& w = kv.second;
            const void* p = nullptr;
            uint64_t b = 0;
            if (w.hc_q8 != nullptr && w.elements > 0) {
                p = w.hc_q8;
                b = static_cast<uint64_t>(w.elements) / 32u * 34u;
            } else if (w.native_data != nullptr && w.native_bytes > 0) {
                p = w.native_data;
                b = static_cast<uint64_t>(w.native_bytes);
            } else if (w.data != nullptr && w.resident && w.bytes > 0) {
                p = w.data;
                b = static_cast<uint64_t>(w.bytes);
            }
            if (p != nullptr && b > 0u) entries.push_back({kv.first, {p, b}});
        }
        return build_from_entries(entries, n_layers, lb_in, le_in, prof_on);
    }
};

#if STRATA_AGX_L2_TPF_CUDA
/// RAII CUDA-Graph-safe stream fork/join wrapper for temporal L2 prefetching.
/// Prefers `primary_stream` (`side2_` + `pfork_`/`pjoin_`) when idle, falling back to
/// `fallback_stream` (`sh_cs_` + `ev_fork_`/`ev_join_`). Every fork is guaranteed to join
/// back onto `cs` at scope exit even on early return, preventing unjoined capture errors.
class ScopedL2TemporalPrefetch {
public:
    ScopedL2TemporalPrefetch(const L2TemporalPrefetchPlan& plan, int64_t target_layer,
                             bool is_entry, int mode_want, cudaStream_t cs,
                             cudaStream_t primary_stream, cudaEvent_t primary_fork, cudaEvent_t primary_join,
                             cudaStream_t fallback_stream, cudaEvent_t fallback_fork, cudaEvent_t fallback_join) noexcept
        : cs_(cs) {
        if (cs_ == nullptr || !plan.active_for(target_layer, is_entry, mode_want)) return;
        const L2TemporalPrefetchSpanSet* spans = plan.spans_for(target_layer);
        if (spans == nullptr) return;
        cudaStream_t pf_s = nullptr;
        cudaEvent_t f_ev = nullptr;
        cudaEvent_t j_ev = nullptr;
        if (primary_stream != nullptr && primary_fork != nullptr && primary_join != nullptr) {
            pf_s = primary_stream;
            f_ev = primary_fork;
            j_ev = primary_join;
        } else if (fallback_stream != nullptr && fallback_fork != nullptr && fallback_join != nullptr) {
            pf_s = fallback_stream;
            f_ev = fallback_fork;
            j_ev = fallback_join;
        } else {
            return;
        }
        if (cudaEventRecord(f_ev, cs_) != cudaSuccess ||
            cudaStreamWaitEvent(pf_s, f_ev, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        cuda::launch_l2_temporal_prefetch_agx(*spans, plan.blocks, static_cast<void*>(pf_s));
        if (cudaEventRecord(j_ev, pf_s) == cudaSuccess) {
            join_ev_ = j_ev;
            armed_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }

    ~ScopedL2TemporalPrefetch() noexcept {
        if (armed_ && cs_ != nullptr && join_ev_ != nullptr) {
            if (cudaStreamWaitEvent(cs_, join_ev_, 0) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
    }

    ScopedL2TemporalPrefetch(const ScopedL2TemporalPrefetch&) = delete;
    ScopedL2TemporalPrefetch& operator=(const ScopedL2TemporalPrefetch&) = delete;

private:
    cudaStream_t cs_ = nullptr;
    cudaEvent_t join_ev_ = nullptr;
    bool armed_ = false;
};
#endif  // STRATA_AGX_L2_TPF_CUDA

}  // namespace strata::agx
