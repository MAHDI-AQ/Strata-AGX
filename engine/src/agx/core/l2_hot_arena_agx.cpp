// src/agx/core/l2_hot_arena_agx.cpp - Runtime manager for sm_89-only Contiguous <= 48.0 MiB
// L2HotArena (`STRATA_L2_HOT_ARENA=1`, default 0 = OFF).
//
// Linked into `strata_core` so WeightTable (strata_core), NativeDense / verify_agx (strata_engine),
// and generate.cpp (strata) share one zero-dependency contiguous L2 arena registry.

#include "strata/agx/l2_hot_arena.hpp"

#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace strata::agx {
namespace {

constexpr int kL2HotMaxDevices = 32;

struct L2HotSlot {
    void*           ptr    = nullptr;
    uint64_t        bytes  = 0;
    L2HotSourceKind source = L2HotSourceKind::kWeightTable;
};

struct L2HotDeviceArena {
    bool                                    active          = false;
    int64_t                                 lb              = -1;
    int64_t                                 le              = -1;
    void*                                   base            = nullptr;
    size_t                                  bytes           = 0;
    size_t                                  shexp_count     = 0;
    size_t                                  router_count    = 0;
    size_t                                  norm_count      = 0;
    size_t                                  ssm_small_count = 0;
    std::unordered_map<std::string, L2HotSlot> wt_slots;
    std::unordered_map<std::string, L2HotSlot> native_data_slots;
    std::unordered_map<std::string, L2HotSlot> native_packed_slots;
};

std::mutex       g_l2_hot_mu;
L2HotDeviceArena g_l2_hot_dev[kL2HotMaxDevices];

bool query_arch_caps(int device, L2HotArchCaps& out) noexcept {
    out = L2HotArchCaps{};
    if (device < 0 || device >= kL2HotMaxDevices) return false;
    int maj = 0, mnr = 0, l2 = 0, max_p = 0, max_w = 0;
    const bool ok =
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&max_w, cudaDevAttrMaxAccessPolicyWindowSize, device) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        return false;
    }
    out.cc_major          = maj;
    out.cc_minor          = mnr;
    out.l2_cache_bytes    = static_cast<int64_t>(l2);
    out.max_persist_bytes = static_cast<int64_t>(max_p);
    out.max_window_bytes  = static_cast<int64_t>(max_w);
    return true;
}

int current_cuda_device() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kL2HotMaxDevices) {
        (void) cudaGetLastError();
        return -1;
    }
    return dev;
}

void free_arena_locked(int device, L2HotDeviceArena& st) noexcept {
    void* ptr = st.base;
    st.active          = false;
    st.lb              = -1;
    st.le              = -1;
    st.base            = nullptr;
    st.bytes           = 0;
    st.shexp_count     = 0;
    st.router_count    = 0;
    st.norm_count      = 0;
    st.ssm_small_count = 0;
    st.wt_slots.clear();
    st.native_data_slots.clear();
    st.native_packed_slots.clear();
    if (ptr == nullptr) return;

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) return;
    (void) cudaGetLastError();
    const strata::core::OnDevice on(device);
    (void) cudaFree(ptr);
    (void) cudaGetLastError();
}

}  // namespace

bool l2_hot_arena_device_eligible_agx(int device) noexcept {
    L2HotArchCaps caps{};
    if (!query_arch_caps(device, caps)) return false;
    return l2_hot_arena_arch_supported(caps);
}

bool l2_hot_arena_prepare_from_candidates_agx(int device,
                                              int64_t lb,
                                              int64_t le,
                                              const std::vector<L2HotCandidate>& candidates,
                                              bool force_enable) noexcept {
    if (device < 0 || device >= kL2HotMaxDevices) return false;
    const bool env_on = force_enable || l2_hot_arena_env_enabled();
    if (!env_on) return false;

    L2HotArchCaps caps{};
    if (!query_arch_caps(device, caps)) return false;
    const L2HotArenaPlan plan = plan_l2_hot_arena_admission(env_on, caps, lb, le, candidates);
    if (!plan.enabled || plan.total_bytes == 0u || plan.total_bytes > kL2HotArenaHardCapBytes) {
        if (plan.sm86_or_wddm_skipped) {
            std::fprintf(stderr,
                         "[strata-agx] l2_hot_arena: clean no-op on dev=%d (sm_%d%d, L2=%.1f MiB, "
                         "max_persist=%.2f MiB; sm_89-only)\n",
                         device, caps.cc_major, caps.cc_minor,
                         static_cast<double>(caps.l2_cache_bytes) / 1048576.0,
                         static_cast<double>(caps.max_persist_bytes) / 1048576.0);
        }
        return false;
    }

    const strata::core::OnDevice on(device);
    void* raw = nullptr;
    const cudaError_t e = cudaMalloc(&raw, plan.total_bytes);
    if (e != cudaSuccess || raw == nullptr) {
        (void) cudaGetLastError();
        std::fprintf(stderr,
                     "[strata-agx] l2_hot_arena: cudaMalloc(%.3f MiB) failed on dev=%d (%s); falling back\n",
                     static_cast<double>(plan.total_bytes) / 1048576.0, device, cudaGetErrorString(e));
        return false;
    }

    std::lock_guard<std::mutex> lk(g_l2_hot_mu);
    L2HotDeviceArena& st = g_l2_hot_dev[device];
    if (st.base != nullptr) {
        free_arena_locked(device, st);
    }
    st.active          = true;
    st.lb              = lb;
    st.le              = le;
    st.base            = raw;
    st.bytes           = plan.total_bytes;
    st.shexp_count     = plan.shexp_count;
    st.router_count    = plan.router_count;
    st.norm_count      = plan.norm_count;
    st.ssm_small_count = plan.ssm_small_count;

    uint8_t* const base_u8 = static_cast<uint8_t*>(raw);
    for (const auto& pl : plan.placements) {
        const L2HotSlot slot{base_u8 + pl.offset, pl.bytes, pl.source};
        if (pl.source == L2HotSourceKind::kWeightTable) {
            st.wt_slots[pl.name] = slot;
        } else if (pl.source == L2HotSourceKind::kNativePacked) {
            st.native_packed_slots[pl.name] = slot;
        } else {
            st.native_data_slots[pl.name] = slot;
        }
    }

    std::fprintf(stderr,
                 "[strata-agx] l2_hot_arena: allocated dev=%d layers=[%lld,%lld) slab=%.3f MiB (<=48.000 MiB) "
                 "tensors=%zu (shexp=%zu router=%zu norm=%zu ssm=%zu skipped_cap=%zu, +0 MiB net VRAM)\n",
                 device, static_cast<long long>(lb), static_cast<long long>(le),
                 static_cast<double>(plan.total_bytes) / 1048576.0,
                 plan.placements.size(), plan.shexp_count, plan.router_count,
                 plan.norm_count, plan.ssm_small_count, plan.skipped_over_cap);
    return true;
}

bool l2_hot_arena_active_on_current_device_agx() noexcept {
    const int dev = current_cuda_device();
    if (dev < 0) return false;
    std::lock_guard<std::mutex> lk(g_l2_hot_mu);
    return g_l2_hot_dev[dev].active && g_l2_hot_dev[dev].base != nullptr;
}

bool l2_hot_arena_has_wt_tensor_agx(const std::string& name) noexcept {
    const int dev = current_cuda_device();
    if (dev < 0) return false;
    std::lock_guard<std::mutex> lk(g_l2_hot_mu);
    const auto& st = g_l2_hot_dev[dev];
    if (!st.active) return false;
    return st.wt_slots.find(name) != st.wt_slots.end();
}

void* l2_hot_arena_wt_ptr_agx(const std::string& name, uint64_t expected_bytes) noexcept {
    const int dev = current_cuda_device();
    if (dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_l2_hot_mu);
    const auto& st = g_l2_hot_dev[dev];
    if (!st.active) return nullptr;
    const auto it = st.wt_slots.find(name);
    if (it == st.wt_slots.end() || it->second.bytes != expected_bytes) return nullptr;
    return it->second.ptr;
}

bool l2_hot_arena_has_native_tensor_agx(const std::string& name, bool for_packed) noexcept {
    const int dev = current_cuda_device();
    if (dev < 0) return false;
    std::lock_guard<std::mutex> lk(g_l2_hot_mu);
    const auto& st = g_l2_hot_dev[dev];
    if (!st.active) return false;
    const auto& tbl = for_packed ? st.native_packed_slots : st.native_data_slots;
    return tbl.find(name) != tbl.end();
}

void* l2_hot_arena_native_ptr_agx(const std::string& name, uint64_t expected_bytes, bool for_packed) noexcept {
    const int dev = current_cuda_device();
    if (dev < 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_l2_hot_mu);
    const auto& st = g_l2_hot_dev[dev];
    if (!st.active) return nullptr;
    const auto& tbl = for_packed ? st.native_packed_slots : st.native_data_slots;
    const auto it = tbl.find(name);
    if (it == tbl.end() || it->second.bytes != expected_bytes) return nullptr;
    return it->second.ptr;
}

bool l2_hot_arena_query_device_agx(int device,
                                   const void*& base_out,
                                   size_t& bytes_out,
                                   size_t* count_out) noexcept {
    base_out  = nullptr;
    bytes_out = 0u;
    if (count_out != nullptr) *count_out = 0u;
    if (device < 0 || device >= kL2HotMaxDevices) return false;
    std::lock_guard<std::mutex> lk(g_l2_hot_mu);
    const auto& st = g_l2_hot_dev[device];
    if (!st.active || st.base == nullptr || st.bytes == 0u || st.bytes > kL2HotArenaHardCapBytes) {
        return false;
    }
    base_out  = st.base;
    bytes_out = st.bytes;
    if (count_out != nullptr) {
        *count_out = st.wt_slots.size() + st.native_data_slots.size() + st.native_packed_slots.size();
    }
    return true;
}

void l2_hot_arena_release_device_agx(int device) noexcept {
    if (device < 0 || device >= kL2HotMaxDevices) return;
    std::lock_guard<std::mutex> lk(g_l2_hot_mu);
    free_arena_locked(device, g_l2_hot_dev[device]);
}

}  // namespace strata::agx
