// src/agx/core/sm86_l2_policy_agx.cpp - WDDM-safe Ampere sm_86 6 MiB L2 persistence runtime helper.
//
// Compiled into strata_engine only when STRATA_AGX_EXT=1. Default OFF (`STRATA_SM86_L2_PERSIST_MIB=0`).

#include "strata/agx/sm86_l2_policy.hpp"

#include "strata/agx/env_prefill.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <mutex>

namespace strata::agx {
namespace {

struct Sm86L2DevState {
    bool probed = false;
    bool supported = false;
    bool limit_set = false;
    bool logged = false;
    int cc_major = 0;
    int cc_minor = 0;
    int64_t l2_cache_bytes = 0;
    int64_t max_persist_bytes = 0;
    int64_t max_window_bytes = 0;
    int64_t last_req_kib = 0;
    size_t active_set_aside = 0;
};

constexpr int kMaxL2Devs = 32;
std::mutex g_l2_mu;
Sm86L2DevState g_l2_dev[kMaxL2Devs];

int64_t current_req_kib() noexcept {
    const auto& pf = prefill_env();
    if (pf.sm86_l2_persist_kib > 0) return pf.sm86_l2_persist_kib;
    return (pf.sm86_l2_persist_mib > 0) ? (pf.sm86_l2_persist_mib << 10) : 0;
}

Sm86L2DevState& probe_locked(int device, int64_t req_kib) noexcept {
    Sm86L2DevState& st = g_l2_dev[device];
    if (st.probed && st.last_req_kib == req_kib) return st;

    const strata::core::OnDevice on(device);
    if (!st.probed) {
        st.probed = true;
        int maj = 0, minr = 0, l2 = 0, max_p = 0, max_w = 0;
        const bool attr_ok =
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_w, cudaDevAttrMaxAccessPolicyWindowSize, device) == cudaSuccess;
        if (!attr_ok) {
            (void) cudaGetLastError();
            st.last_req_kib = req_kib;
            return st;
        }
        st.cc_major = maj;
        st.cc_minor = minr;
        st.l2_cache_bytes = static_cast<int64_t>(l2);
        st.max_persist_bytes = static_cast<int64_t>(max_p);
        st.max_window_bytes = static_cast<int64_t>(max_w);
    }

    st.last_req_kib = req_kib;
    st.supported = false;
    st.active_set_aside = 0u;

    Sm86L2PolicyInput in{};
    in.req_kib = req_kib;
    in.req_mib = req_kib >> 10;
    in.l2_cache_bytes = st.l2_cache_bytes;
    in.max_persist_bytes = st.max_persist_bytes;
    in.max_window_bytes = st.max_window_bytes;
    in.target_bytes = static_cast<size_t>(st.max_persist_bytes > 0 ? st.max_persist_bytes : 0);
    in.cc_major = st.cc_major;
    in.cc_minor = st.cc_minor;

    const Sm86L2PolicyPlan plan = plan_sm86_l2_persistence(in);
    if (!plan.enabled || plan.set_aside_bytes == 0u) {
        if (req_kib > 0 && !st.logged) {
            st.logged = true;
            std::fprintf(stderr,
                         "strata-agx l2: STRATA_SM86_L2_PERSIST_MIB=%.2f skipped on dev=%d "
                         "(sm_%d%d, L2=%.1f MiB, max_persist=%.2f MiB; WDDM/unsupported)\n",
                         static_cast<double>(req_kib) / 1024.0, device, st.cc_major, st.cc_minor,
                         static_cast<double>(st.l2_cache_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(st.max_persist_bytes) / (1024.0 * 1024.0));
        }
        return st;
    }

    const cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, plan.set_aside_bytes);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        if (!st.logged) {
            st.logged = true;
            std::fprintf(stderr,
                         "strata-agx l2: cudaDeviceSetLimit(PersistingL2=%.2f MiB) unsupported on dev=%d (%s); "
                         "continuing with streaming L2\n",
                         static_cast<double>(plan.set_aside_bytes) / (1024.0 * 1024.0),
                         device, cudaGetErrorString(e));
        }
        return st;
    }

    st.supported = true;
    st.limit_set = true;
    st.active_set_aside = plan.set_aside_bytes;
    if (!st.logged) {
        st.logged = true;
        std::fprintf(stderr,
                     "strata-agx l2: persisting L2 armed on dev=%d (sm_%d%d, L2=%.1f MiB, "
                     "set_aside=%.2f MiB, clamped_small_l2=%d)\n",
                     device, st.cc_major, st.cc_minor,
                     static_cast<double>(st.l2_cache_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(plan.set_aside_bytes) / (1024.0 * 1024.0),
                     plan.clamped_small_l2 ? 1 : 0);
    }
    return st;
}

}  // namespace

bool sm86_l2_init_device_agx(int device) noexcept {
    const int64_t req_kib = current_req_kib();
    if (req_kib <= 0 || device < 0 || device >= kMaxL2Devs) return false;
    std::lock_guard<std::mutex> lk(g_l2_mu);
    return probe_locked(device, req_kib).supported;
}

size_t sm86_l2_active_set_aside_agx(int device) noexcept {
    if (device < 0 || device >= kMaxL2Devs) return 0u;
    std::lock_guard<std::mutex> lk(g_l2_mu);
    return g_l2_dev[device].supported ? g_l2_dev[device].active_set_aside : 0u;
}

void sm86_l2_fill_window_attr_agx(const Sm86L2PolicyPlan& plan,
                                  const void* base_ptr,
                                  void* cuda_stream_attr_out) noexcept {
    if (cuda_stream_attr_out == nullptr) return;
    auto& attr = *static_cast<cudaStreamAttrValue*>(cuda_stream_attr_out);
    attr = cudaStreamAttrValue{};
    attr.accessPolicyWindow.base_ptr  = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = plan.window_bytes;
    attr.accessPolicyWindow.hitRatio  = plan.hit_ratio;
    attr.accessPolicyWindow.hitProp   = (plan.hit_prop == Sm86L2AccessProp::kPersisting)
                                          ? cudaAccessPropertyPersisting
                                          : cudaAccessPropertyNormal;
    // Contract invariant: NEVER set cudaAccessPropertyStreaming so hot activations/GDN/KV stay warm.
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
}

bool sm86_l2_apply_window_agx(int device, void* stream, const void* base_ptr, size_t target_bytes) noexcept {
    const int64_t req_kib = current_req_kib();
    if (req_kib <= 0 || device < 0 || device >= kMaxL2Devs ||
        stream == nullptr || base_ptr == nullptr || target_bytes < kSm86L2LineBytes) {
        return false;
    }

    Sm86L2PolicyInput in{};
    {
        std::lock_guard<std::mutex> lk(g_l2_mu);
        Sm86L2DevState& cur_st = g_l2_dev[device];
        if (!cur_st.probed || cur_st.last_req_kib != req_kib) {
            // Never invoke cudaDeviceSetLimit during active CUDA Graph capture; fail closed on query error.
            const strata::core::OnDevice on_probe(device);
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const cudaError_t cap_e = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap_st);
            if (cap_e != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
                (void) cudaGetLastError();
                return false;
            }
            (void) probe_locked(device, req_kib);
        }
        if (!cur_st.supported) return false;
        in.req_kib = req_kib;
        in.req_mib = req_kib >> 10;
        in.l2_cache_bytes = cur_st.l2_cache_bytes;
        in.max_persist_bytes = cur_st.max_persist_bytes;
        in.max_window_bytes = cur_st.max_window_bytes;
        in.target_bytes = target_bytes;
        in.cc_major = cur_st.cc_major;
        in.cc_minor = cur_st.cc_minor;
    }

    const Sm86L2PolicyPlan plan = plan_sm86_l2_persistence(in);
    if (!plan.enabled || plan.window_bytes == 0u || plan.hit_ratio <= 0.0f) return false;

    const strata::core::OnDevice on(device);
    cudaStreamAttrValue attr{};
    sm86_l2_fill_window_attr_agx(plan, base_ptr, &attr);
    const cudaError_t e =
        cudaStreamSetAttribute(static_cast<cudaStream_t>(stream), cudaStreamAttributeAccessPolicyWindow, &attr);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void sm86_l2_reset_window_agx(int device, void* stream) noexcept {
    if (device < 0 || device >= kMaxL2Devs) return;
    bool was_armed = false;
    {
        std::lock_guard<std::mutex> lk(g_l2_mu);
        was_armed = g_l2_dev[device].limit_set;
    }
    if (!was_armed) return;

    int probe_dev = -1;
    const cudaError_t probe = cudaGetDevice(&probe_dev);
    if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) return;

    const strata::core::OnDevice on(device);
    if (stream != nullptr) {
        // Stream-ordered window clear only: never call context-global cudaCtxResetPersistingL2Cache()
        // while async kernels or concurrent streams are in-flight (and stay CUDA-Graph capture legal).
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        (void) cudaStreamSetAttribute(static_cast<cudaStream_t>(stream), cudaStreamAttributeAccessPolicyWindow, &attr);
    } else {
        // Quiescent teardown reset only when stream == nullptr.
        (void) cudaCtxResetPersistingL2Cache();
    }
    (void) cudaGetLastError();
}

}  // namespace strata::agx
