// src/agx/core/l2_policy_arbiter_agx.cpp - Process-wide Unified L2 Cache Persistence Arbiter
// and Contiguous MTP Dense Weight L2 Pinning (`STRATA_L2_MTP_DENSE_PIN=1`, default=0).
//
// Auto-globbed into `strata_engine` via `agx_extensions.cmake` when STRATA_AGX_EXT=1.
// Enforces a single per-device `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)`,
// `missProp = cudaAccessPropertyNormal`, zero mid-flight `cudaCtxResetPersistingL2Cache()`,
// and strict CUDA Graph capture safety.

#include "strata/agx/l2_policy_arbiter.hpp"

#include "strata/agx/device_profile.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/on_device.hpp"

#include <algorithm>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::agx {
namespace {

constexpr int kL2ArbiterMaxDevices = kDeviceProfileMaxDevices;

struct L2ArbiterDevState {
    bool           probed            = false;
    bool           supported         = false;
    bool           owns_limit        = false;
    bool           logged            = false;
    bool           teardown_deferred = false;
    L2ArbiterArch  arch              = L2ArbiterArch::kUnsupported;
    L2ArbiterOwner owner             = L2ArbiterOwner::kNone;
    int            cc_major          = 0;
    int            cc_minor          = 0;
    int64_t        l2_cache_bytes    = 0;
    int64_t        max_persist_bytes = 0;
    int64_t        max_window_bytes  = 0;
    size_t         active_set_aside  = 0;
};

struct MtpDenseEntry {
    int         device    = -1;
    const void* dense_ptr = nullptr;
    size_t      bytes     = 0;
};

std::mutex                 g_arb_mu;
L2ArbiterDevState          g_arb_dev[kL2ArbiterMaxDevices];
std::vector<MtpDenseEntry> g_mtp_dense_entries;

struct MtpPinDepthSlot {
    int   device = -1;
    void* stream = nullptr;
    int   depth  = 0;
};
constexpr size_t kMaxTlsMtpPinSlots = 16u;
thread_local MtpPinDepthSlot g_tls_mtp_pin_slots[kMaxTlsMtpPinSlots]{};

MtpPinDepthSlot* find_or_alloc_tls_mtp_pin_slot(int device, void* stream) noexcept {
    MtpPinDepthSlot* first_free = nullptr;
    for (size_t i = 0; i < kMaxTlsMtpPinSlots; ++i) {
        if (g_tls_mtp_pin_slots[i].depth > 0 &&
            g_tls_mtp_pin_slots[i].device == device &&
            g_tls_mtp_pin_slots[i].stream == stream) {
            return &g_tls_mtp_pin_slots[i];
        }
        if (first_free == nullptr && g_tls_mtp_pin_slots[i].depth == 0) {
            first_free = &g_tls_mtp_pin_slots[i];
        }
    }
    if (first_free != nullptr) {
        first_free->device = device;
        first_free->stream = stream;
        first_free->depth = 0;
    }
    return first_free;
}

bool has_active_mtp_dense_locked(int device) noexcept {
    for (const auto& e : g_mtp_dense_entries) {
        if (e.device == device && e.dense_ptr != nullptr && e.bytes > 0u) return true;
    }
    return false;
}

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

const char* arch_name(L2ArbiterArch a) noexcept {
    switch (a) {
        case L2ArbiterArch::kGa102SplitL2:      return "GA102-split2x3MiB";
        case L2ArbiterArch::kAd102UnifiedL2:    return "AD102-unified72MiB";
        case L2ArbiterArch::kGenericAmperePlus: return "sm80+-generic";
        default:                                return "unsupported";
    }
}

const char* owner_name(L2ArbiterOwner o) noexcept {
    switch (o) {
        case L2ArbiterOwner::kExplicitPersistMib: return "l2_persist_mib";
        case L2ArbiterOwner::kMtpDensePin:        return "l2_mtp_dense_pin";
        case L2ArbiterOwner::kSmallL2Policy:      return "sm86_l2_persist";
        case L2ArbiterOwner::kSplitL2Policy:      return "split_l2_persist";
        default:                                  return "none";
    }
}

int64_t current_small_l2_kib() noexcept {
    const auto& pf = prefill_env();
    if (pf.sm86_l2_persist_kib > 0) return pf.sm86_l2_persist_kib;
    return (pf.sm86_l2_persist_mib > 0) ? (pf.sm86_l2_persist_mib << 10) : 0;
}

bool any_policy_enabled(bool split_l2_enable) noexcept {
    const auto& e = env();
    return (e.l2_persist_mib > 0ull) || e.l2_mtp_dense_pin || (current_small_l2_kib() > 0) || split_l2_enable;
}

L2ArbiterDevState& init_device_locked(int device, bool split_l2_enable, int64_t split_l2_req_mib) noexcept {
    L2ArbiterDevState& st = g_arb_dev[device];

    const strata::core::OnDevice on(device);
    if (!st.probed) {
        st.probed = true;
        const DeviceProfile prof = device_profile_agx(device);
        if (!prof.is_initialized() || !prof.is_cuda()) {
            return st;
        }
        st.cc_major          = prof.cc_major();
        st.cc_minor          = prof.cc_minor();
        st.l2_cache_bytes    = static_cast<int64_t>(prof.l2_cache_bytes);
        st.max_persist_bytes = prof.supports_l2_persist() ? static_cast<int64_t>(prof.max_persist_l2_bytes) : 0;
        st.max_window_bytes  = prof.supports_l2_persist() ? static_cast<int64_t>(prof.max_access_policy_win_bytes) : 0;
    }

    size_t existing_lim = 0u;
    if (cudaDeviceGetLimit(&existing_lim, cudaLimitPersistingL2CacheSize) != cudaSuccess) {
        (void) cudaGetLastError();
        existing_lim = 0u;
    }

    L2ArbiterInput in{};
    in.persist_mib          = env().l2_persist_mib;
    in.mtp_dense_pin        = env().l2_mtp_dense_pin;
    in.small_l2_kib         = current_small_l2_kib();
    in.split_l2_persist     = split_l2_enable;
    in.split_l2_req_mib     = split_l2_req_mib;
    in.l2_cache_bytes       = st.l2_cache_bytes;
    in.max_persist_bytes    = st.max_persist_bytes;
    in.max_window_bytes     = st.max_window_bytes;
    in.existing_limit_bytes = existing_lim;
    in.cc_major             = st.cc_major;
    in.cc_minor             = st.cc_minor;
    // Allow raising an undersized driver-default limit (e.g. AD102 13.50 MiB default -> 48.00 MiB)
    // up to min(desired, arch_cap) without ever shrinking an already-larger external limit.
    in.allow_raise_existing = true;

    const L2ArbiterPlan plan = plan_l2_arbiter(in);
    st.arch = plan.arch;
    if (!plan.enabled || plan.set_aside_bytes == 0u) {
        if (st.supported) return st;
        if (any_policy_enabled(split_l2_enable) && !st.logged) {
            st.logged = true;
            std::fprintf(stderr,
                         "strata-agx l2-arbiter: skipped on dev=%d (sm_%d%d, L2=%.1f MiB, max_persist=%.2f MiB; WDDM/unsupported)\n",
                         device, st.cc_major, st.cc_minor,
                         static_cast<double>(st.l2_cache_bytes) / 1048576.0,
                         static_cast<double>(st.max_persist_bytes) / 1048576.0);
        }
        return st;
    }

    if (st.supported && st.active_set_aside >= plan.set_aside_bytes) {
        return st;
    }

    if (plan.adopted_existing && existing_lim > 0u) {
        st.supported        = true;
        st.owns_limit       = false;
        st.owner            = plan.owner;
        st.active_set_aside = plan.set_aside_bytes;
        if (!st.logged) {
            st.logged = true;
            std::fprintf(stderr,
                         "strata-agx l2-arbiter: adopted limit on dev=%d (%s sm_%d%d, owner=%s, set_aside=%.2f MiB, existing=%.2f MiB)\n",
                         device, arch_name(plan.arch), st.cc_major, st.cc_minor, owner_name(plan.owner),
                         static_cast<double>(plan.set_aside_bytes) / 1048576.0,
                         static_cast<double>(existing_lim) / 1048576.0);
        }
        return st;
    }

    const cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, plan.set_aside_bytes);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        if (existing_lim > 0u) {
            // Raising failed (e.g. driver policy): degrade gracefully by adopting existing_lim.
            st.supported        = true;
            st.owns_limit       = false;
            st.owner            = plan.owner;
            st.active_set_aside = std::min(plan.set_aside_bytes, existing_lim);
            return st;
        }
        if (!st.logged) {
            st.logged = true;
            std::fprintf(stderr,
                         "strata-agx l2-arbiter: cudaDeviceSetLimit(%.2f MiB) skipped on dev=%d (%s)\n",
                         static_cast<double>(plan.set_aside_bytes) / 1048576.0,
                         device, cudaGetErrorString(e));
        }
        return st;
    }

    st.supported        = true;
    st.owns_limit       = true;
    st.owner            = plan.owner;
    st.active_set_aside = plan.set_aside_bytes;
    if (!st.logged || existing_lim < plan.set_aside_bytes) {
        st.logged = true;
        std::fprintf(stderr,
                     "strata-agx l2-arbiter: armed on dev=%d (%s sm_%d%d, owner=%s, L2=%.1f MiB, "
                     "prev=%.2f MiB -> set_aside=%.2f MiB, missProp=Normal)\n",
                     device, arch_name(plan.arch), st.cc_major, st.cc_minor, owner_name(plan.owner),
                     static_cast<double>(st.l2_cache_bytes) / 1048576.0,
                     static_cast<double>(existing_lim) / 1048576.0,
                     static_cast<double>(plan.set_aside_bytes) / 1048576.0);
    }
    return st;
}

}  // namespace

size_t l2_arbiter_init_device_agx(int device, bool split_l2_enable, int64_t split_l2_req_mib) noexcept {
    if (device < 0 || device >= kL2ArbiterMaxDevices) return 0u;
    if (!any_policy_enabled(split_l2_enable)) return 0u;
    std::lock_guard<std::mutex> lk(g_arb_mu);
    const L2ArbiterDevState& st = init_device_locked(device, split_l2_enable, split_l2_req_mib);
    return st.supported ? st.active_set_aside : 0u;
}

bool l2_arbiter_apply_window_agx(int device,
                                 void* stream,
                                 const void* base_ptr,
                                 size_t target_bytes,
                                 bool split_l2_enable,
                                 int64_t split_l2_req_mib) noexcept {
    if (device < 0 || device >= kL2ArbiterMaxDevices ||
        stream == nullptr || base_ptr == nullptr || target_bytes < kL2ArbiterLineBytes) {
        return false;
    }
    if (!any_policy_enabled(split_l2_enable)) return false;
    const bool capturing = stream_is_capturing(stream);

    size_t set_aside = 0u;
    size_t max_win   = 0u;
    {
        std::lock_guard<std::mutex> lk(g_arb_mu);
        L2ArbiterDevState& cur = g_arb_dev[device];
        if (!cur.supported) {
            // Strictly forbid cudaDeviceSetLimit during active CUDA Graph capture; require pre-init.
            if (capturing) return false;
            (void) init_device_locked(device, split_l2_enable, split_l2_req_mib);
        }
        if (!cur.supported || cur.active_set_aside == 0u || cur.max_window_bytes <= 0) {
            return false;
        }
        set_aside = cur.active_set_aside;
        max_win   = static_cast<size_t>(cur.max_window_bytes);
    }

    const L2ArbiterWindowPlan wp = plan_l2_arbiter_window(set_aside, max_win, target_bytes);
    if (!wp.active || wp.window_bytes == 0u || wp.hit_ratio <= 0.0f) return false;

    const strata::core::OnDevice on(device);
    cudaStreamAttrValue attr{};
    std::memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr  = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = wp.window_bytes;
    attr.accessPolicyWindow.hitRatio  = wp.hit_ratio;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    // Contract invariant: NEVER set cudaAccessPropertyStreaming so hot activations/GDN/KV stay warm.
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;

    const cudaError_t e = cudaStreamSetAttribute(
        static_cast<cudaStream_t>(stream), cudaStreamAttributeAccessPolicyWindow, &attr);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void l2_arbiter_reset_window_agx(int device, void* stream) noexcept {
    if (device < 0 || device >= kL2ArbiterMaxDevices || stream == nullptr) return;
    bool supported = false;
    {
        std::lock_guard<std::mutex> lk(g_arb_mu);
        supported = g_arb_dev[device].supported;
    }
    if (!supported) return;

    // Stream-ordered reset ONLY: never call context-global cudaCtxResetPersistingL2Cache() mid-flight.
    const strata::core::OnDevice on(device);
    cudaStreamAttrValue clear_attr{};
    std::memset(&clear_attr, 0, sizeof(clear_attr));
    clear_attr.accessPolicyWindow.base_ptr  = nullptr;
    clear_attr.accessPolicyWindow.num_bytes = 0u;
    clear_attr.accessPolicyWindow.hitRatio  = 0.0f;
    clear_attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
    clear_attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(static_cast<cudaStream_t>(stream),
                               cudaStreamAttributeAccessPolicyWindow, &clear_attr) != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

void l2_arbiter_teardown_device_agx(int device) noexcept {
    if (device < 0 || device >= kL2ArbiterMaxDevices) return;
    bool owns = false;
    bool was_supported = false;
    {
        std::lock_guard<std::mutex> lk(g_arb_mu);
        if (has_active_mtp_dense_locked(device)) {
            // Defer L2 limit wipe while any live MtpDrafter still holds a registered dense slab on device.
            g_arb_dev[device].teardown_deferred = true;
            return;
        }
        owns          = g_arb_dev[device].owns_limit;
        was_supported = g_arb_dev[device].supported;
        g_arb_dev[device] = L2ArbiterDevState{};
    }
    if (!was_supported || !owns) return;
    // Anti-Xid teardown guard: never call CUDA APIs if runtime is already unloading.
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) return;
    (void) cudaGetLastError();
    const strata::core::OnDevice on(device);
    (void) cudaCtxResetPersistingL2Cache();
    (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u);
    (void) cudaGetLastError();
}

size_t l2_arbiter_active_set_aside_agx(int device) noexcept {
    if (device < 0 || device >= kL2ArbiterMaxDevices) return 0u;
    std::lock_guard<std::mutex> lk(g_arb_mu);
    return g_arb_dev[device].supported ? g_arb_dev[device].active_set_aside : 0u;
}

L2ArbiterOwner l2_arbiter_active_owner_agx(int device) noexcept {
    if (device < 0 || device >= kL2ArbiterMaxDevices) return L2ArbiterOwner::kNone;
    std::lock_guard<std::mutex> lk(g_arb_mu);
    return g_arb_dev[device].supported ? g_arb_dev[device].owner : L2ArbiterOwner::kNone;
}

void l2_arbiter_register_mtp_dense_agx(int device, const void* dense_ptr, size_t dense_bytes) noexcept {
    if (device < 0 || device >= kL2ArbiterMaxDevices || dense_ptr == nullptr || dense_bytes == 0u) return;
    {
        std::lock_guard<std::mutex> lk(g_arb_mu);
        bool updated = false;
        for (auto& e : g_mtp_dense_entries) {
            if (e.device == device && e.dense_ptr == dense_ptr) {
                e.bytes = dense_bytes;
                updated = true;
                break;
            }
        }
        if (!updated) {
            g_mtp_dense_entries.push_back(MtpDenseEntry{device, dense_ptr, dense_bytes});
        }
    }
    // Pre-arm persisting L2 limit at model load time (strictly outside CUDA Graph capture) when opted in.
    if (env().l2_mtp_dense_pin) {
        (void) l2_arbiter_init_device_agx(device);
    }
}

void l2_arbiter_unregister_mtp_dense_agx(int device, const void* dense_ptr) noexcept {
    if (dense_ptr == nullptr) return;
    bool run_deferred_teardown = false;
    {
        std::lock_guard<std::mutex> lk(g_arb_mu);
        for (size_t i = 0; i < g_mtp_dense_entries.size();) {
            if (g_mtp_dense_entries[i].device == device && g_mtp_dense_entries[i].dense_ptr == dense_ptr) {
                g_mtp_dense_entries[i] = g_mtp_dense_entries.back();
                g_mtp_dense_entries.pop_back();
            } else {
                ++i;
            }
        }
        if (device >= 0 && device < kL2ArbiterMaxDevices &&
            g_arb_dev[device].teardown_deferred && !has_active_mtp_dense_locked(device)) {
            run_deferred_teardown = true;
        }
    }
    if (run_deferred_teardown) {
        l2_arbiter_teardown_device_agx(device);
    }
}

size_t l2_arbiter_lookup_mtp_dense_bytes_agx(int device, const void* dense_ptr) noexcept {
    if (dense_ptr == nullptr) return 0u;
    std::lock_guard<std::mutex> lk(g_arb_mu);
    for (const auto& e : g_mtp_dense_entries) {
        if (e.device == device && e.dense_ptr == dense_ptr) {
            return e.bytes;
        }
    }
    return 0u;
}

bool l2_arbiter_apply_mtp_dense_pin_agx(int device, void* stream, const void* dense_ptr) noexcept {
    if (!env().l2_mtp_dense_pin) return false;
    if (stream == nullptr || dense_ptr == nullptr) return false;
    const size_t dense_bytes = l2_arbiter_lookup_mtp_dense_bytes_agx(device, dense_ptr);
    if (dense_bytes < kL2ArbiterLineBytes) return false;
    const bool ok = l2_arbiter_apply_window_agx(device, stream, dense_ptr, dense_bytes);
    static std::atomic<bool> s_logged_mtp_pin{false};
    if (ok && !stream_is_capturing(stream) && !s_logged_mtp_pin.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] l2_mtp_dense_pin: active (dev=%d, dense=%.2f MiB, set_aside=%.2f MiB, missProp=Normal)\n",
                     device,
                     static_cast<double>(dense_bytes) / 1048576.0,
                     static_cast<double>(l2_arbiter_active_set_aside_agx(device)) / 1048576.0);
    }
    return ok;
}

void l2_arbiter_reset_for_tests_agx() noexcept {
    std::lock_guard<std::mutex> lk(g_arb_mu);
    for (int d = 0; d < kL2ArbiterMaxDevices; ++d) {
        g_arb_dev[d] = L2ArbiterDevState{};
    }
    g_mtp_dense_entries.clear();
}

ScopedL2MtpDensePin::ScopedL2MtpDensePin(int device, void* stream, const void* dense_ptr) noexcept
    : device_(device), stream_(stream) {
    if (!env().l2_mtp_dense_pin) return;
    MtpPinDepthSlot* slot = find_or_alloc_tls_mtp_pin_slot(device, stream);
    if (slot != nullptr && slot->depth > 0) {
        nested_ = true;
        ++slot->depth;
        return;
    }
    active_ = l2_arbiter_apply_mtp_dense_pin_agx(device, stream, dense_ptr);
    if (active_ && slot != nullptr) {
        ++slot->depth;
    }
}

ScopedL2MtpDensePin::~ScopedL2MtpDensePin() noexcept {
    if (!nested_ && !active_) return;
    MtpPinDepthSlot* slot = find_or_alloc_tls_mtp_pin_slot(device_, stream_);
    if (nested_) {
        if (slot != nullptr && slot->depth > 0) {
            --slot->depth;
            if (slot->depth == 0) { slot->device = -1; slot->stream = nullptr; }
        }
        return;
    }
    if (active_) {
        if (slot != nullptr && slot->depth > 0) {
            --slot->depth;
            if (slot->depth == 0) { slot->device = -1; slot->stream = nullptr; }
        }
        l2_arbiter_reset_window_agx(device_, stream_);
    }
}

}  // namespace strata::agx
