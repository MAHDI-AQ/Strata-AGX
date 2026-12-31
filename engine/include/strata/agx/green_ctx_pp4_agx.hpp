#pragma once
// include/strata/agx/green_ctx_pp4_agx.hpp - CUDA 12.4 Green Context stream fallback & multi-stage pool.
//
// Extends single-GPU GreenPartition to multi-stage pipeline-parallel (PP2/PP4) serving:
//   1. Header-only CUDA 12.4 fallback (`cuCtxFromGreenCtx` + RAII `cuCtxPushCurrent_v2` /
//      `cuStreamCreateWithPriority(..., CU_STREAM_NON_BLOCKING, prio)` / `cuCtxPopCurrent_v2`)
//      when the driver lacks CUDA 12.5's `cuGreenCtxStreamCreate`.
//   2. `GreenPartitionPoolAgx`: per-stage disjoint Green Context pool owning each stage's
//      low-priority prefill streams (`pf_cs`, `pf_side`) and optional shared decode pipeline
//      stream (`dec_stream`) with strict stream-before-context RAII teardown order.

#include "strata/agx/ext_state.hpp"
#include "strata/agx/sm86_green_ctx.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#if !defined(STRATA_GREEN_CTX_FORCE_STUB) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)
#if defined(__has_include)
#if __has_include(<cuda_runtime.h>) && __has_include(<cuda.h>)
#include <cuda_runtime.h>
#include <cuda.h>
#endif
#endif
#endif

#if !defined(STRATA_GREEN_CTX_FORCE_STUB) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12040) && defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
#include <cuda.h>
#include <cuda_runtime.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#define STRATA_AGX_HAVE_GREEN_CTX_124 1
#else
#define STRATA_AGX_HAVE_GREEN_CTX_124 0
#endif

namespace strata::core {
class GreenPartition;
}  // namespace strata::core

namespace strata::agx {

namespace detail {

#if STRATA_AGX_HAVE_GREEN_CTX_124
struct GreenCtx124Api {
    using fn_cuCtxFromGreenCtx = CUresult (CUDAAPI *)(CUcontext*, CUgreenCtx);
    using fn_cuCtxPushCurrent = CUresult (CUDAAPI *)(CUcontext);
    using fn_cuCtxPopCurrent = CUresult (CUDAAPI *)(CUcontext*);
    using fn_cuStreamCreateWithPriority = CUresult (CUDAAPI *)(CUstream*, unsigned int, int);

    fn_cuCtxFromGreenCtx ctx_from_green = nullptr;
    fn_cuCtxPushCurrent ctx_push = nullptr;
    fn_cuCtxPopCurrent ctx_pop = nullptr;
    fn_cuStreamCreateWithPriority stream_create_prio = nullptr;
    bool loaded = false;
};

inline const GreenCtx124Api& green_ctx_124_api() noexcept {
    static const GreenCtx124Api api = []() noexcept {
        GreenCtx124Api a{};
#if defined(_WIN32)
        HMODULE h = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) h = LoadLibraryA("nvcuda.dll");
        if (!h) return a;
        auto sym = [&](const char* name) -> void* { return reinterpret_cast<void*>(GetProcAddress(h, name)); };
#else
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return a;
        auto sym = [&](const char* name) -> void* { return dlsym(h, name); };
#endif
        a.ctx_from_green = reinterpret_cast<GreenCtx124Api::fn_cuCtxFromGreenCtx>(sym("cuCtxFromGreenCtx"));
        a.ctx_push = reinterpret_cast<GreenCtx124Api::fn_cuCtxPushCurrent>(sym("cuCtxPushCurrent_v2"));
        if (!a.ctx_push) {
            a.ctx_push = reinterpret_cast<GreenCtx124Api::fn_cuCtxPushCurrent>(sym("cuCtxPushCurrent"));
        }
        a.ctx_pop = reinterpret_cast<GreenCtx124Api::fn_cuCtxPopCurrent>(sym("cuCtxPopCurrent_v2"));
        if (!a.ctx_pop) {
            a.ctx_pop = reinterpret_cast<GreenCtx124Api::fn_cuCtxPopCurrent>(sym("cuCtxPopCurrent"));
        }
        a.stream_create_prio =
            reinterpret_cast<GreenCtx124Api::fn_cuStreamCreateWithPriority>(sym("cuStreamCreateWithPriority"));
        a.loaded = (a.ctx_from_green != nullptr && a.ctx_push != nullptr &&
                    a.ctx_pop != nullptr && a.stream_create_prio != nullptr);
        return a;
    }();
    return api;
}
#endif

}  // namespace detail

/// Returns true iff the CUDA driver exposes CUDA 12.4 Green Context stream fallback symbols.
inline bool green_ctx_has_124_fallback_agx() noexcept {
#if STRATA_AGX_HAVE_GREEN_CTX_124
    return detail::green_ctx_124_api().loaded;
#else
    return false;
#endif
}

/// Create a non-blocking prioritized stream bound to `green_ctx` using CUDA 12.4's
/// `cuCtxFromGreenCtx` + RAII `cuCtxPushCurrent_v2`/`cuCtxPopCurrent_v2` + `cuStreamCreateWithPriority`.
/// Guarantees the thread's active CUDA context stack is always restored even on error.
inline bool green_ctx_create_stream_124_agx(
    void* green_ctx,
    int device,
    void** out_stream,
    int priority = 0) noexcept {
#if STRATA_AGX_HAVE_GREEN_CTX_124
    (void) device;
    if (green_ctx == nullptr || out_stream == nullptr) return false;
    const auto& api = detail::green_ctx_124_api();
    if (!api.loaded) return false;

    CUcontext g_cu_ctx = nullptr;
    if (api.ctx_from_green(&g_cu_ctx, reinterpret_cast<CUgreenCtx>(green_ctx)) != CUDA_SUCCESS ||
        g_cu_ctx == nullptr) {
        return false;
    }
    if (api.ctx_push(g_cu_ctx) != CUDA_SUCCESS) return false;

    struct CtxPopGuard {
        detail::GreenCtx124Api::fn_cuCtxPopCurrent pop_fn;
        ~CtxPopGuard() noexcept {
            CUcontext popped = nullptr;
            (void) pop_fn(&popped);
        }
    } pop_guard{api.ctx_pop};

    CUstream s = nullptr;
    if (api.stream_create_prio(&s, CU_STREAM_NON_BLOCKING, priority) != CUDA_SUCCESS || s == nullptr) {
        return false;
    }
    *out_stream = reinterpret_cast<void*>(s);
    return true;
#else
    (void) green_ctx;
    (void) device;
    (void) out_stream;
    (void) priority;
    return false;
#endif
}

/// Manages per-stage disjoint CUDA Green Contexts and owned prefill/decode streams across N stages.
/// Declared before `stages`, `sp`, `ver`, `ver_b`, `df2`, `slot_df2` so every consumer stream is
/// destroyed strictly before `~GreenPartitionPoolAgx()` destroys its own streams and then contexts.
class GreenPartitionPoolAgx {
public:
    GreenPartitionPoolAgx() noexcept;
    ~GreenPartitionPoolAgx() noexcept;

    GreenPartitionPoolAgx(const GreenPartitionPoolAgx&) = delete;
    GreenPartitionPoolAgx& operator=(const GreenPartitionPoolAgx&) = delete;

    /// Initialize disjoint (prefill + decode) Green Contexts + low-priority prefill streams on every
    /// stage device in `stage_devs`. Atomic: if any stage fails, tears down cleanly and returns false.
    bool init(const std::vector<int>& stage_devs,
              int requested_prefill_sms,
              int64_t min_tokens,
              std::string& err) noexcept;

    /// Lazily create and return a high-priority Decode Green Context stream owned by this pool
    /// (for shared `pl_stream[st]` in pipelined windows). Destroyed before `cuGreenCtxDestroy`.
    void* ensure_decode_stream(size_t stage_idx) noexcept;

    /// Destroy all pool-owned streams first, then all per-stage Green Context partitions.
    void destroy() noexcept;

    bool active() const noexcept { return active_; }
    size_t size() const noexcept { return stages_.size(); }
    int64_t min_tokens() const noexcept { return min_tokens_; }

    const strata::core::GreenPartition* stage_partition(size_t stage_idx) const noexcept;
    const strata::core::GreenPartition* partition_for_device(int device) const noexcept;
    void* prefill_cs(size_t stage_idx) const noexcept;
    void* prefill_side(size_t stage_idx) const noexcept;
    int stage_device(size_t stage_idx) const noexcept;

private:
    struct StageEntry {
        int device = 0;
        std::unique_ptr<strata::core::GreenPartition> part;
        void* pf_cs = nullptr;
        void* pf_side = nullptr;
        void* dec_stream = nullptr;
    };

    std::vector<StageEntry> stages_;
    int64_t min_tokens_ = 512;
    bool active_ = false;
};

/// Initialize `pool` for multi-stage PP2/PP4 serving and log actual per-stage SM partition counts.
bool green_pool_init_stages_agx(
    GreenPartitionPoolAgx& pool,
    int primary_dev,
    const std::vector<int>& extra_stage_devs,
    int requested_prefill_sms,
    int64_t min_tokens,
    bool eligible_mode) noexcept;

/// Helper returning true when `STRATA_PIPED_CONCURRENT` is enabled in the process environment.
bool green_piped_concurrent_env_agx() noexcept;

/// Bind per-stage low-priority Green Context prefill streams and G3 token threshold onto a stage.
void prefill_bind_green_streams_agx(
    ExtPtr<PrefillExt>& ext,
    void* green_pf_cs,
    void* green_pf_side,
    int64_t min_tokens) noexcept;

/// Pure CPU-testable `STRATA_PP_MICRO_GREEN=1` opt-in cache & `64/64` (`4090`) / `40/40` (`3090`) planner.
inline std::atomic<int>& pp_micro_green_env_cache_agx() noexcept {
    static std::atomic<int> s_val{-1};  // -1=uninit, 0=off, 1=on(1024), 512=on(512), 1024=on(1024)
    return s_val;
}

inline std::atomic<int>& pp_micro_green_slice_cache_agx() noexcept {
    static std::atomic<int> s_slice{-1};  // -1=uninit, 512 or 1024
    return s_slice;
}

inline bool pp_micro_green_enabled_agx() noexcept {
    auto& st = pp_micro_green_env_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PP_MICRO_GREEN");
        if (e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0')) {
            v = 0;
        } else {
            const int parsed = std::atoi(e);
            v = (parsed == 512) ? 512 : ((parsed == 1024) ? 1024 : 1);
        }
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

/// Preemptible slice token budget under `STRATA_PP_MICRO_GREEN=1` when decode is active:
/// strictly `{512, 1024}` (default `1024`; `STRATA_PP_MICRO_GREEN=512` or `STRATA_PP_MICRO_GREEN_SLICE=512` selects `512`).
inline int64_t pp_micro_green_slice_tokens_agx() noexcept {
    auto& sl = pp_micro_green_slice_cache_agx();
    int v = sl.load(std::memory_order_acquire);
    if (v < 0) {
        (void) pp_micro_green_enabled_agx();
        const int main_v = pp_micro_green_env_cache_agx().load(std::memory_order_acquire);
        const char* e = std::getenv("STRATA_PP_MICRO_GREEN_SLICE");
        int req = (e != nullptr && e[0] != '\0') ? std::atoi(e) : ((main_v == 512 || main_v == 1024) ? main_v : 1024);
        v = (req <= 512 && req > 0) ? 512 : 1024;
        sl.store(v, std::memory_order_release);
    }
    return static_cast<int64_t>(v);
}

inline void pp_micro_green_reset_for_tests_agx() noexcept {
    pp_micro_green_env_cache_agx().store(-1, std::memory_order_release);
    pp_micro_green_slice_cache_agx().store(-1, std::memory_order_release);
}

struct PpMicroGreenSplitPlan {
    int prefill_sms = 0;
    int decode_sms = 0;
    bool valid = false;
};

/// Pure CPU-testable symmetric SM partitioner for `STRATA_PP_MICRO_GREEN=1`:
///   - RTX 4090 (`sm_89`, `128` SMs): `64 PF / 64 DEC`
///   - RTX 3090 (`sm_86`, `82` SMs):  `40 PF / 40 DEC`
///   - Generic `sm_80+` fallback: aligned half (8-SM aligned on Ada+, 4-SM aligned on Ampere).
inline PpMicroGreenSplitPlan pp_micro_green_plan_sms_agx(int total_sms, int cc_major, int cc_minor) noexcept {
    PpMicroGreenSplitPlan out{};
    if (cc_major < 8 || total_sms < 16) return out;
    if (cc_major == 8 && cc_minor == 9 && total_sms == 128) {
        out.prefill_sms = 64;
        out.decode_sms = 64;
        out.valid = true;
        return out;
    }
    if (cc_major == 8 && cc_minor == 6 && total_sms == 82) {
        out.prefill_sms = 40;
        out.decode_sms = 40;
        out.valid = true;
        return out;
    }
    const bool is_ada_plus = (cc_major > 8) || (cc_major == 8 && cc_minor >= 9);
    const int align = is_ada_plus ? 8 : 4;
    const int pf = ((total_sms / 2) / align) * align;
    const int dec = ((total_sms - pf) / align) * align;
    if (pf < align || dec < align) return out;
    out.prefill_sms = pf;
    out.decode_sms = dec;
    out.valid = true;
    return out;
}

/// Idle-aware Green Context stream binder predicate (`STRATA_PP_MICRO_GREEN=1`):
/// When `pp_micro_green_on` is true, binds `prefill_cs(k)` ONLY while `batch_on || pipe_inflight`
/// (`0` active decode slots -> stays on primary full `128`/`82` SMs for `0%` solo TTFT loss).
inline bool green_idle_aware_bind_prefill_agx(
    bool pp_micro_green_on,
    bool green_pool_active,
    bool batch_on,
    bool pipe_inflight) noexcept {
    if (!green_pool_active) return false;
    if (!pp_micro_green_on) return true;
    return batch_on || pipe_inflight;
}

/// Pure CPU-testable resolver turning `STRATA_SM86_GREEN_CTX` (`"70,12"`, `"112,16"`, `"96,32"`,
/// `"auto"`) or `STRATA_PP_MICRO_GREEN=1` (`64/64` on 4090, `40/40` on 3090) into a prefill SM count
/// when explicit `base_req` (`STRATA_GREEN_PREFILL_SMS`) <= 0.
/// Explicit `base_req > 0` always takes precedence; returns 0 on off/invalid/unsupported specs.
inline int green_resolve_prefill_sms_from_spec_agx(
    int base_req,
    const char* spec,
    int total_sms,
    int cc_major,
    int cc_minor,
    bool pp_micro_green_on = false) noexcept {
    if (base_req > 0) return base_req;
    Sm86GreenCtxInput in{};
    in.spec = spec;
    in.total_sms = total_sms;
    in.cc_major = cc_major;
    in.cc_minor = cc_minor;
    const Sm86GreenCtxPlan plan = plan_sm86_green_ctx_split(in);
    if (plan.enabled && plan.secondary_sms > 0) return plan.secondary_sms;
    if (pp_micro_green_on) {
        const PpMicroGreenSplitPlan mg = pp_micro_green_plan_sms_agx(total_sms, cc_major, cc_minor);
        if (mg.valid && mg.prefill_sms > 0) return mg.prefill_sms;
    }
    return 0;
}

/// Device-querying resolver invoked at startup when `STRATA_GREEN_PREFILL_SMS` is unset (`base_req <= 0`)
/// and `STRATA_SM86_GREEN_CTX` is configured. Logs the resolved SM split once; returns 0 if off/unsupported.
int green_resolve_prefill_sms_agx(int base_req, int primary_dev) noexcept;

/// Live self-test exercising the CUDA 12.4 `cuCtxFromGreenCtx` + RAII `cuCtxPushCurrent_v2` /
/// `cuStreamCreateWithPriority` / `cuCtxPopCurrent_v2` fallback path directly on `device`.
bool green_ctx_test_124_stream_roundtrip_agx(int device, int req_pf_sms, std::string& err) noexcept;

/// Status returned by cross-Green-Context non-blocking stream event fences (`conc-green-ctx`, `#385732`).
enum class GreenCrossCtxFenceStatus : int {
    kOk = 0,
    kInvalidArgs = 1,
    kSameStreamAlias = 2,
    kCaptureActive = 3,
    kCudaError = 4,
};

/// Pure CPU-testable `#385732` guard verifying disjoint streams and zero active CUDA Graph capture
/// before creating any cross-Green-Context event fence.
inline GreenCrossCtxFenceStatus green_cross_ctx_fence_check_agx(
    const void* src_stream,
    const void* dst_stream,
    bool src_capturing,
    bool dst_capturing) noexcept {
    if (src_stream == nullptr || dst_stream == nullptr) return GreenCrossCtxFenceStatus::kInvalidArgs;
    if (src_stream == dst_stream) return GreenCrossCtxFenceStatus::kSameStreamAlias;
    if (src_capturing || dst_capturing) return GreenCrossCtxFenceStatus::kCaptureActive;
    return GreenCrossCtxFenceStatus::kOk;
}

/// Returns true iff ANY stream in `streams[0..count)` on `devices[0..count)` is actively capturing
/// a CUDA Graph (or if `cudaStreamIsCapturing` fails / inputs are invalid -> fail closed).
bool green_any_stream_capturing_agx(const int* devices, void* const* streams, int count) noexcept;

/// Record a non-blocking CUDA event on `src_stream` and enqueue `cudaStreamWaitEvent(dst_stream, ev, 0)`
/// strictly OUTSIDE CUDA Graph capture (`#385732` zero cross-Green-Context graph edge invariant).
/// `slot_idx` selects a persistent per-stage event slot (`0..15`, e.g., `stage_idx` for pre-fence,
/// `8 + stage_idx` for post-fence) managed by a leak-safe registry (zero static-destructor CUDA calls).
GreenCrossCtxFenceStatus green_fence_streams_outside_capture_agx(
    int slot_idx,
    int device,
    void* src_stream,
    void* dst_stream) noexcept;

}  // namespace strata::agx
