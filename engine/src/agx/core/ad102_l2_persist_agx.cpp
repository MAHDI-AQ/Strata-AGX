// src/agx/core/ad102_l2_persist_agx.cpp - AD102 (72 MiB) & General sm_80+ L2 Cache Persistence
// Policy and CUDA-Graph-Safe AccessPolicyWindow Guard (`STRATA_L2_PERSIST_MIB`, default 0).

#include "strata/agx/ad102_l2_persist.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/on_device.hpp"

#include <algorithm>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstring>

namespace strata::agx {
namespace {

constexpr int kAd102MaxDevices = 64;

struct DeviceL2CacheInfo {
    std::atomic<bool>   probed{false};
    std::atomic<size_t> l2_bytes{0};
    std::atomic<size_t> persist_max{0};
    std::atomic<size_t> max_window{0};
    std::atomic<size_t> active_set_aside{0};
};

DeviceL2CacheInfo g_l2_dev[kAd102MaxDevices];

bool ensure_device_probed(int dev) noexcept {
    if (dev < 0 || dev >= kAd102MaxDevices) return false;
    auto& d = g_l2_dev[dev];
    if (d.probed.load(std::memory_order_acquire)) {
        return d.persist_max.load(std::memory_order_relaxed) > 0u;
    }
    ScopedCaptureRelaxed relax;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const size_t l2 = prop.l2CacheSize > 0 ? static_cast<size_t>(prop.l2CacheSize) : 0u;
    const size_t pmax = prop.persistingL2CacheMaxSize > 0
                            ? static_cast<size_t>(prop.persistingL2CacheMaxSize)
                            : 0u;
    const size_t wmax = prop.accessPolicyMaxWindowSize > 0
                            ? static_cast<size_t>(prop.accessPolicyMaxWindowSize)
                            : 0u;
    d.l2_bytes.store(l2, std::memory_order_relaxed);
    d.persist_max.store(pmax, std::memory_order_relaxed);
    d.max_window.store(wmax, std::memory_order_relaxed);
    d.probed.store(true, std::memory_order_release);
    return pmax > 0u;
}

}  // namespace

size_t ad102_l2_init_device_with_mib_agx(int dev, uint64_t req_mib) noexcept {
    if (dev < 0 || dev >= kAd102MaxDevices) return 0u;
    if (req_mib == 0ull) return 0u;
    if (!ensure_device_probed(dev)) return 0u;

    auto& d = g_l2_dev[dev];
    const auto plan = plan_ad102_l2_persistence(
        req_mib,
        d.l2_bytes.load(std::memory_order_relaxed),
        d.persist_max.load(std::memory_order_relaxed),
        d.max_window.load(std::memory_order_relaxed),
        0u);
    if (!plan.active || plan.set_aside_bytes == 0u) return 0u;

    ScopedCaptureRelaxed relax;
    const strata::core::OnDevice on(dev);
    const cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, plan.set_aside_bytes);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "[strata-agx] ad102_l2: skipped on dev=%d (req=%llu MiB, err=%d)\n",
                     dev, static_cast<unsigned long long>(req_mib), static_cast<int>(e));
        return 0u;
    }
    d.active_set_aside.store(plan.set_aside_bytes, std::memory_order_release);
    std::fprintf(stderr, "[strata-agx] ad102_l2: armed on dev=%d (set_aside=%.2f MiB, req=%llu MiB, max=%.2f MiB, evict_last_hot=%d)\n",
                 dev,
                 static_cast<double>(plan.set_aside_bytes) / 1048576.0,
                 static_cast<unsigned long long>(req_mib),
                 static_cast<double>(d.persist_max.load(std::memory_order_relaxed)) / 1048576.0,
                 env().l2_evict_last_hot ? 1 : 0);
    return plan.set_aside_bytes;
}

size_t ad102_l2_init_device_agx(int dev) noexcept {
    const uint64_t req_mib = env().l2_persist_mib;
    if (req_mib == 0ull) return 0u;
    return ad102_l2_init_device_with_mib_agx(dev, req_mib);
}

size_t ad102_l2_active_set_aside_agx(int dev) noexcept {
    if (dev < 0 || dev >= kAd102MaxDevices) return 0u;
    return g_l2_dev[dev].active_set_aside.load(std::memory_order_acquire);
}

size_t ad102_l2_max_window_agx(int dev) noexcept {
    if (dev < 0 || dev >= kAd102MaxDevices) return 0u;
    (void) ensure_device_probed(dev);
    return g_l2_dev[dev].max_window.load(std::memory_order_acquire);
}

size_t ad102_l2_persisting_max_agx(int dev) noexcept {
    if (dev < 0 || dev >= kAd102MaxDevices) return 0u;
    (void) ensure_device_probed(dev);
    return g_l2_dev[dev].persist_max.load(std::memory_order_acquire);
}

bool ad102_l2_reset_device_for_tests_agx(int dev) noexcept {
    if (dev < 0 || dev >= kAd102MaxDevices) return false;
    ScopedCaptureRelaxed relax;
    const strata::core::OnDevice on(dev);
    const cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    g_l2_dev[dev].active_set_aside.store(0u, std::memory_order_release);
    return true;
}

Ad102L2AccessWindowGuard::Ad102L2AccessWindowGuard(
    void* stream, int dev, void* base_ptr, size_t num_bytes, size_t override_set_aside_bytes) noexcept
    : stream_(stream) {
    if (stream == nullptr || base_ptr == nullptr || num_bytes == 0u || dev < 0 || dev >= kAd102MaxDevices) {
        return;
    }
    if (!ensure_device_probed(dev)) return;

    auto& d = g_l2_dev[dev];
    const size_t pmax = d.persist_max.load(std::memory_order_relaxed);
    const size_t wmax = d.max_window.load(std::memory_order_relaxed);
    const size_t sa_active = d.active_set_aside.load(std::memory_order_acquire);
    const size_t sa = (override_set_aside_bytes > 0u)
                          ? std::min(override_set_aside_bytes, pmax)
                          : sa_active;
    if (sa == 0u || wmax == 0u) return;

    const size_t win_bytes = std::min(num_bytes, wmax);
    if (win_bytes == 0u) return;

    const float ratio = static_cast<float>(sa) / static_cast<float>(win_bytes);
    const float clamped_ratio = (ratio >= 1.0f) ? 1.0f : ((ratio > 0.0f) ? ratio : 0.0f);

    cudaStreamAttrValue attr{};
    std::memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr  = base_ptr;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = clamped_ratio;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    // NEVER set missProp = cudaAccessPropertyStreaming: keep hot activations & GDN states warm in L2.
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;

    const cudaError_t e = cudaStreamSetAttribute(
        static_cast<cudaStream_t>(stream), cudaStreamAttributeAccessPolicyWindow, &attr);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    window_bytes_ = win_bytes;
    hit_ratio_    = clamped_ratio;
    active_       = true;
}

Ad102L2AccessWindowGuard::~Ad102L2AccessWindowGuard() noexcept {
    if (!active_ || stream_ == nullptr) return;
    cudaStreamAttrValue clear_attr{};
    std::memset(&clear_attr, 0, sizeof(clear_attr));
    clear_attr.accessPolicyWindow.base_ptr  = nullptr;
    clear_attr.accessPolicyWindow.num_bytes = 0u;
    clear_attr.accessPolicyWindow.hitRatio  = 0.0f;
    clear_attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
    clear_attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(static_cast<cudaStream_t>(stream_),
                               cudaStreamAttributeAccessPolicyWindow, &clear_attr) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    active_ = false;
}

}  // namespace strata::agx
