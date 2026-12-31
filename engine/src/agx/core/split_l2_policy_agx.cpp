// src/agx/core/split_l2_policy_agx.cpp - Partition-Aware GA102 (<= 2.8 MiB) /
// AD102 (48-54 MiB) Split-L2 Persistence Runtime Helper (`STRATA_L2_PERSIST_SPLIT=1`, default=0).
//
// Auto-globbed into `strata_engine` via `agx_extensions.cmake` when STRATA_AGX_EXT=1.
// Zero collision with existing `sm86_l2_policy_agx.cpp` or Ada L2 persistence helpers.

#include "strata/agx/split_l2_policy.hpp"

#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <mutex>

namespace strata::agx {
namespace {

constexpr int kMaxAgxL2Devs = 32;

struct AgxL2DevState {
    bool             probed            = false;
    bool             supported         = false;
    bool             split_l2_owns_limit = false;
    bool             logged            = false;
    AgxL2ArchKind arch              = AgxL2ArchKind::kUnsupported;
    int              cc_major          = 0;
    int              cc_minor          = 0;
    int64_t          l2_cache_bytes    = 0;
    int64_t          max_persist_bytes = 0;
    int64_t          max_window_bytes  = 0;
    size_t           existing_limit    = 0;
    size_t           active_set_aside  = 0;
};

std::mutex       g_vl2_mu;
AgxL2DevState g_vl2_dev[kMaxAgxL2Devs];

bool stream_is_capturing(void* stream) noexcept {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on query error
    }
    return st != cudaStreamCaptureStatusNone;
}

const char* arch_label(AgxL2ArchKind k) noexcept {
    switch (k) {
        case AgxL2ArchKind::kGa102SplitL2:      return "GA102-split2x3MiB";
        case AgxL2ArchKind::kAd102UnifiedL2:    return "AD102-unified72MiB";
        case AgxL2ArchKind::kGenericAmperePlus: return "sm80+-generic";
        default:                                   return "unsupported";
    }
}

AgxL2DevState& probe_locked(int device, bool enabled, int64_t req_mib, bool force_override) noexcept {
    AgxL2DevState& st = g_vl2_dev[device];
    if (st.probed) return st;
    st.probed = true;

    const strata::core::OnDevice on(device);
    int maj = 0, minr = 0, l2 = 0, max_p = 0, max_w = 0;
    const bool attr_ok =
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&max_w, cudaDevAttrMaxAccessPolicyWindowSize, device) == cudaSuccess;
    if (!attr_ok) {
        (void) cudaGetLastError();
        return st;
    }

    size_t cur_lim = 0u;
    if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) != cudaSuccess) {
        (void) cudaGetLastError();
        cur_lim = 0u;
    }

    st.cc_major          = maj;
    st.cc_minor          = minr;
    st.l2_cache_bytes    = static_cast<int64_t>(l2);
    st.max_persist_bytes = static_cast<int64_t>(max_p);
    st.max_window_bytes  = static_cast<int64_t>(max_w);
    st.existing_limit    = cur_lim;

    AgxL2PolicyInput in{};
    in.enabled              = enabled;
    in.req_mib              = req_mib;
    in.l2_cache_bytes       = st.l2_cache_bytes;
    in.max_persist_bytes    = st.max_persist_bytes;
    in.max_window_bytes     = st.max_window_bytes;
    in.existing_limit_bytes = force_override ? 0u : cur_lim;
    in.target_bytes         = static_cast<size_t>(max_p > 0 ? max_p : 0);
    in.cc_major             = maj;
    in.cc_minor             = minr;

    const AgxL2PolicyPlan plan = plan_split_l2_persistence(in);
    st.arch = plan.arch;
    if (!plan.enabled || plan.set_aside_bytes == 0u) {
        if (enabled && !st.logged) {
            st.logged = true;
            std::fprintf(stderr,
                         "strata-agx split-l2: skipped on dev=%d (sm_%d%d, L2=%.1f MiB, max_persist=%.1f MiB; WDDM/unsupported)\n",
                         device, maj, minr,
                         static_cast<double>(l2) / (1024.0 * 1024.0),
                         static_cast<double>(max_p) / (1024.0 * 1024.0));
        }
        return st;
    }

    // Zero cudaDeviceSetLimit wars in production: if another subsystem already armed a persisting
    // L2 set-aside (or STRATA_SM86_L2_PERSIST_MIB is active), adopt min(plan, cur_lim) without stomping.
    const bool external_l2_active = !force_override && ((cur_lim > 0u) || (prefill_env().sm86_l2_persist_mib > 0));
    if (external_l2_active && cur_lim > 0u) {
        st.supported         = true;
        st.split_l2_owns_limit = false;
        st.active_set_aside  = plan.set_aside_bytes;
        if (!st.logged) {
            st.logged = true;
            std::fprintf(stderr,
                         "strata-agx split-l2: adopted existing limit on dev=%d (%s sm_%d%d, existing=%.2f MiB, window_cap=%.2f MiB)\n",
                         device, arch_label(plan.arch), maj, minr,
                         static_cast<double>(cur_lim) / (1024.0 * 1024.0),
                         static_cast<double>(plan.set_aside_bytes) / (1024.0 * 1024.0));
        }
        return st;
    }

    const cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, plan.set_aside_bytes);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        if (!st.logged) {
            st.logged = true;
            std::fprintf(stderr,
                         "strata-agx split-l2: cudaDeviceSetLimit(%.2f MiB) unsupported on dev=%d (%s); streaming L2\n",
                         static_cast<double>(plan.set_aside_bytes) / (1024.0 * 1024.0),
                         device, cudaGetErrorString(e));
        }
        return st;
    }

    st.supported         = true;
    st.split_l2_owns_limit = true;
    st.active_set_aside  = plan.set_aside_bytes;
    if (!st.logged) {
        st.logged = true;
        std::fprintf(stderr,
                     "strata-agx split-l2: armed on dev=%d (%s sm_%d%d, L2=%.1f MiB, set_aside=%.2f MiB, ga102_clamp=%d)\n",
                     device, arch_label(plan.arch), maj, minr,
                     static_cast<double>(l2) / (1024.0 * 1024.0),
                     static_cast<double>(plan.set_aside_bytes) / (1024.0 * 1024.0),
                     plan.clamped_ga102_split ? 1 : 0);
    }
    return st;
}

}  // namespace

bool split_l2_init_device_agx(int device, bool force_enable, int64_t override_mib) noexcept {
    const bool en = force_enable || env().l2_persist_split;
    if (!en || device < 0 || device >= kMaxAgxL2Devs) return false;
    const int64_t req_mib = (override_mib >= 0) ? override_mib : static_cast<int64_t>(env().l2_persist_split_mib);
    std::lock_guard<std::mutex> lk(g_vl2_mu);
    return probe_locked(device, true, req_mib, force_enable).supported;
}

bool split_l2_apply_window_agx(int device, void* stream, const void* base_ptr, size_t target_bytes,
                                bool force_enable, int64_t override_mib) noexcept {
    const bool en = force_enable || env().l2_persist_split;
    if (!en || device < 0 || device >= kMaxAgxL2Devs ||
        stream == nullptr || base_ptr == nullptr || target_bytes < kAgxL2LineBytes) {
        return false;
    }
    if (stream_is_capturing(stream)) return false;
    const int64_t req_mib = (override_mib >= 0) ? override_mib : static_cast<int64_t>(env().l2_persist_split_mib);

    AgxL2PolicyInput in{};
    {
        std::lock_guard<std::mutex> lk(g_vl2_mu);
        const AgxL2DevState& st = probe_locked(device, true, req_mib, force_enable);
        if (!st.supported) return false;
        in.enabled              = true;
        in.req_mib              = req_mib;
        in.l2_cache_bytes       = st.l2_cache_bytes;
        in.max_persist_bytes    = st.max_persist_bytes;
        in.max_window_bytes     = st.max_window_bytes;
        in.existing_limit_bytes = st.active_set_aside;
        in.target_bytes         = target_bytes;
        in.cc_major             = st.cc_major;
        in.cc_minor             = st.cc_minor;
    }

    const AgxL2PolicyPlan plan = plan_split_l2_persistence(in);
    if (!plan.enabled || plan.window_bytes == 0u || plan.hit_ratio <= 0.0f) return false;

    const strata::core::OnDevice on(device);
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = plan.window_bytes;
    attr.accessPolicyWindow.hitRatio  = plan.hit_ratio;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    // Unified L2 arbiter invariant: NEVER set cudaAccessPropertyStreaming so hot activations/GDN/KV stay warm.
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    const cudaError_t e =
        cudaStreamSetAttribute(static_cast<cudaStream_t>(stream), cudaStreamAttributeAccessPolicyWindow, &attr);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void split_l2_reset_window_agx(int device, void* stream) noexcept {
    if (device < 0 || device >= kMaxAgxL2Devs || stream == nullptr) return;
    if (stream_is_capturing(stream)) return;
    bool supported = false;
    {
        std::lock_guard<std::mutex> lk(g_vl2_mu);
        supported = g_vl2_dev[device].supported;
    }
    if (!supported) return;

    // Stream-ordered window clear ONLY: never call context-global cudaCtxResetPersistingL2Cache() mid-flight.
    const strata::core::OnDevice on(device);
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = nullptr;
    attr.accessPolicyWindow.num_bytes = 0u;
    attr.accessPolicyWindow.hitRatio  = 0.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    (void) cudaStreamSetAttribute(static_cast<cudaStream_t>(stream), cudaStreamAttributeAccessPolicyWindow, &attr);
    (void) cudaGetLastError();
}

void split_l2_teardown_device_agx(int device) noexcept {
    if (device < 0 || device >= kMaxAgxL2Devs) return;
    bool owns = false;
    bool was_supported = false;
    {
        std::lock_guard<std::mutex> lk(g_vl2_mu);
        owns          = g_vl2_dev[device].split_l2_owns_limit;
        was_supported = g_vl2_dev[device].supported;
        g_vl2_dev[device] = AgxL2DevState{};
    }
    if (!was_supported) return;
    if (owns) {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) return;
        (void) cudaGetLastError();
        const strata::core::OnDevice on(device);
        (void) cudaCtxResetPersistingL2Cache();
        (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u);
        (void) cudaGetLastError();
    }
}

size_t split_l2_active_set_aside_agx(int device) noexcept {
    if (device < 0 || device >= kMaxAgxL2Devs) return 0u;
    std::lock_guard<std::mutex> lk(g_vl2_mu);
    return g_vl2_dev[device].supported ? g_vl2_dev[device].active_set_aside : 0u;
}

}  // namespace strata::agx
