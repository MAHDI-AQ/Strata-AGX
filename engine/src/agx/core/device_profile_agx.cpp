// src/agx/core/device_profile_agx.cpp - Capture-safe, hot/cold-split per-GPU DeviceProfile cache.
//
// Linked into `strata_core` (never duplicated into strata_engine) so strata_core, strata_kernels,
// strata_prefill, strata_engine, and standalone unit tests share a single zero-cycle cache.
//
// Concurrency & CUDA Graph invariants:
//   - Hot cache line array `g_hot_slots[64]` is strictly separated from cold `g_init_mu[64]`
//     and cold `g_pci_bus_ids[64]` to prevent false sharing (especially under MSVC 80 B std::mutex).
//   - Hot path is a single acquire load on `state == kSlotReady` (~1 ns, zero mutex).
//   - Cold path brackets metadata queries in `ScopedCaptureRelaxed` and uses ONLY
//     `cudaDeviceGetAttribute`, `cudaDriverGetVersion`, `cudaDeviceGetPCIBusId`, and dynamic
//     `cuDeviceTotalMem_v2` (NEVER `cudaSetDevice`, `cudaGetDeviceProperties`, or `cudaMemGetInfo`).
//   - Transient capture errors drain `cudaGetLastError()` and return a conservative fallback
//     WITHOUT publishing `kSlotReady`, preventing permanent cache poisoning.

#include "strata/agx/device_profile.hpp"
#include "strata/agx/cuda_capture_guard.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace strata::agx {
namespace {

constexpr uint8_t kSlotEmpty = 0u;
constexpr uint8_t kSlotReady = 1u;

// Hot path array: strictly separated from cold mutexes and PCI strings.
struct alignas(64) HotSlot {
    std::atomic<uint8_t> state{kSlotEmpty};
    DeviceProfile        prof{};
};

// Cold synchronization and metadata arrays live in separate cache-line-aligned storage.
struct alignas(64) ColdMutexSlot {
    std::mutex mu;
};

struct alignas(64) ColdPciSlot {
    char bus_id[16] = {};
};

HotSlot       g_hot_slots[kDeviceProfileMaxDevices];
ColdMutexSlot g_init_mu[kDeviceProfileMaxDevices];
ColdPciSlot   g_pci_bus_ids[kDeviceProfileMaxDevices];

std::atomic<DeviceProfileQueryFn> g_test_query_hook{nullptr};
std::atomic<bool>                 g_warned_legacy_ntl_env{false};

bool is_truthy_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    size_t len = std::strlen(v);
    while (len > 0 && (v[len - 1] == ' ' || v[len - 1] == '\t' || v[len - 1] == '\r' || v[len - 1] == '\n')) --len;
    if (len == 1) return v[0] == '1';
    auto eq_ci = [&](const char* lit) noexcept -> bool {
        const size_t n = std::strlen(lit);
        if (len != n) return false;
        for (size_t i = 0; i < n; ++i) {
            unsigned char c = static_cast<unsigned char>(v[i]);
            if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
            if (c != static_cast<unsigned char>(lit[i])) return false;
        }
        return true;
    };
    return eq_ci("true") || eq_ci("on") || eq_ci("yes");
}

bool parse_int32_env(const char* v, int32_t& out) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return false;
    if (val < -2147483647L - 1L || val > 2147483647L) return false;
    out = static_cast<int32_t>(val);
    return true;
}

#if STRATA_AGX_CAPTURE_RELAXED_AVAILABLE
bool is_transient_capture_error(cudaError_t err) noexcept {
    return err == cudaErrorStreamCaptureInvalidated ||
           err == cudaErrorStreamCaptureUnsupported ||
           err == cudaErrorStreamCaptureUnjoined ||
           err == cudaErrorStreamCaptureIsolation ||
           err == cudaErrorStreamCaptureImplicit;
}

uint32_t query_vram_total_mib_driver_api(int device_id) noexcept {
    // Dynamically resolve cuDeviceGet + cuDeviceTotalMem_v2 (fallback cuDeviceTotalMem)
    // so strata_core has zero link dependency on libcuda/nvcuda and never invokes
    // cudaMemGetInfo or cudaGetDeviceProperties during CUDA Graph capture.
    using FnCuInit           = int (*)(unsigned int);
    using FnCuDeviceGet      = int (*)(int*, int);
    using FnCuDeviceTotalMem = int (*)(size_t*, int);

    struct DriverFns {
        FnCuInit           init      = nullptr;
        FnCuDeviceGet      dev_get   = nullptr;
        FnCuDeviceTotalMem total_mem = nullptr;
    };

    static const DriverFns fns = []() noexcept -> DriverFns {
        DriverFns d{};
#if defined(_WIN32)
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        if (h == nullptr) {
            h = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        }
        if (h != nullptr) {
            d.init      = reinterpret_cast<FnCuInit>(GetProcAddress(h, "cuInit"));
            d.dev_get   = reinterpret_cast<FnCuDeviceGet>(GetProcAddress(h, "cuDeviceGet"));
            d.total_mem = reinterpret_cast<FnCuDeviceTotalMem>(GetProcAddress(h, "cuDeviceTotalMem_v2"));
            if (d.total_mem == nullptr) {
                d.total_mem = reinterpret_cast<FnCuDeviceTotalMem>(GetProcAddress(h, "cuDeviceTotalMem"));
            }
        }
#elif defined(__linux__)
        void* h = nullptr;
#ifdef RTLD_NOLOAD
        h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
#endif
        if (h == nullptr) {
            h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        }
        if (h == nullptr) {
            h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (h != nullptr) {
            d.init      = reinterpret_cast<FnCuInit>(dlsym(h, "cuInit"));
            d.dev_get   = reinterpret_cast<FnCuDeviceGet>(dlsym(h, "cuDeviceGet"));
            d.total_mem = reinterpret_cast<FnCuDeviceTotalMem>(dlsym(h, "cuDeviceTotalMem_v2"));
            if (d.total_mem == nullptr) {
                d.total_mem = reinterpret_cast<FnCuDeviceTotalMem>(dlsym(h, "cuDeviceTotalMem"));
            }
        }
#endif
        return d;
    }();

    if (fns.dev_get == nullptr || fns.total_mem == nullptr) {
        return 0u;
    }

    int cu_dev = 0;
    int rc     = fns.dev_get(&cu_dev, device_id);
    if (rc == 3 && fns.init != nullptr) {  // CUDA_ERROR_NOT_INITIALIZED
        if (fns.init(0u) == 0) {
            rc = fns.dev_get(&cu_dev, device_id);
        }
    }
    if (rc != 0) return 0u;

    size_t total_bytes = 0u;
    if (fns.total_mem(&total_bytes, cu_dev) != 0 || total_bytes == 0u) {
        return 0u;
    }
    const uint64_t mib = static_cast<uint64_t>(total_bytes) >> 20;
    return mib > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(mib);
}

bool query_cuda_device_profile(int device_id,
                               DeviceProfile& out,
                               char pci_bus_id_out[16],
                               bool& transient_capture_err) noexcept {
    transient_capture_err = false;
    pci_bus_id_out[0]     = '\0';

    ScopedCaptureRelaxed relax;

    auto get_attr = [&](int& val, cudaDeviceAttr attr, bool required) noexcept -> bool {
        val = 0;
        const cudaError_t e = cudaDeviceGetAttribute(&val, attr, device_id);
        if (e == cudaSuccess) return true;
        if (is_transient_capture_error(e)) {
            transient_capture_err = true;
        }
        (void) cudaGetLastError();
        return !required;
    };

    int cc_maj = 0, cc_min = 0, sm_count = 0, l2_bytes = 0;
    int max_persist = 0, max_win = 0, max_smem_optin = 0;
    int max_blocks = 0, max_threads = 0, max_regs = 0;
    int tcc_driver = 0, exec_timeout = 0, driver_ver = 0;

    if (!get_attr(cc_maj, cudaDevAttrComputeCapabilityMajor, true) ||
        !get_attr(cc_min, cudaDevAttrComputeCapabilityMinor, true) ||
        !get_attr(sm_count, cudaDevAttrMultiProcessorCount, true)) {
        return false;
    }
    if (transient_capture_err) return false;

    (void) get_attr(l2_bytes, cudaDevAttrL2CacheSize, false);
    (void) get_attr(max_persist, cudaDevAttrMaxPersistingL2CacheSize, false);
    (void) get_attr(max_win, cudaDevAttrMaxAccessPolicyWindowSize, false);
    (void) get_attr(max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, false);
    (void) get_attr(max_blocks, cudaDevAttrMaxBlocksPerMultiprocessor, false);
    (void) get_attr(max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, false);
    (void) get_attr(max_regs, cudaDevAttrMaxRegistersPerMultiprocessor, false);
    (void) get_attr(tcc_driver, cudaDevAttrTccDriver, false);
    (void) get_attr(exec_timeout, cudaDevAttrKernelExecTimeout, false);
    if (transient_capture_err) return false;

    const cudaError_t drv_e = cudaDriverGetVersion(&driver_ver);
    if (drv_e != cudaSuccess) {
        if (is_transient_capture_error(drv_e)) {
            transient_capture_err = true;
            (void) cudaGetLastError();
            return false;
        }
        (void) cudaGetLastError();
        driver_ver = 0;
    }

    char pci_buf[16] = {};
    const cudaError_t pci_e = cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), device_id);
    if (pci_e == cudaSuccess) {
        pci_buf[sizeof(pci_buf) - 1] = '\0';
        std::memcpy(pci_bus_id_out, pci_buf, sizeof(pci_buf));
    } else {
        if (is_transient_capture_error(pci_e)) {
            transient_capture_err = true;
            (void) cudaGetLastError();
            return false;
        }
        (void) cudaGetLastError();
    }

    const bool wsl2_dxg = detect_wsl2_dxg_agx();
#if defined(_WIN32)
    const bool is_wddm = (tcc_driver == 0);
#else
    const bool is_wddm = wsl2_dxg;
#endif

    DeviceProfileRawAttrs raw{};
    raw.device_id                   = device_id;
    raw.cc_major                    = cc_maj;
    raw.cc_minor                    = cc_min;
    raw.sm_count                    = sm_count;
    raw.l2_cache_bytes              = l2_bytes;
    raw.max_persist_l2_bytes        = max_persist;
    raw.max_access_policy_win_bytes = max_win;
    raw.max_smem_optin_bytes        = max_smem_optin;
    raw.max_blocks_per_sm           = max_blocks;
    raw.max_threads_per_sm          = max_threads;
    raw.max_regs_per_sm             = max_regs;
    raw.driver_version              = driver_ver;
    raw.vram_total_mib              = query_vram_total_mib_driver_api(device_id);
    // Compile-time anti-HIP guard: STRATA_AGX_CAPTURE_RELAXED_AVAILABLE is strictly 0 under HIP/SYCL/Metal.
    raw.is_cuda                     = true;
    raw.is_wddm                     = is_wddm;
    raw.kernel_exec_timeout         = (exec_timeout != 0);

    out = build_device_profile_from_attrs_agx(raw);
    return true;
}
#else
bool query_cuda_device_profile(int /*device_id*/,
                               DeviceProfile& /*out*/,
                               char pci_bus_id_out[16],
                               bool& transient_capture_err) noexcept {
    pci_bus_id_out[0]     = '\0';
    transient_capture_err = false;
    return false;
}
#endif

}  // namespace

bool detect_wsl2_dxg_agx() noexcept {
#if defined(__linux__)
    return ::access("/dev/dxg", F_OK) == 0;
#else
    return false;
#endif
}

DeviceProfile device_profile_agx(int device_id) noexcept {
    if (device_id < 0 || device_id >= kDeviceProfileMaxDevices) {
        return make_fallback_device_profile_agx(device_id);
    }

    HotSlot& slot = g_hot_slots[device_id];
    if (slot.state.load(std::memory_order_acquire) == kSlotReady) {
        return slot.prof;
    }

    std::lock_guard<std::mutex> lk(g_init_mu[device_id].mu);
    if (slot.state.load(std::memory_order_relaxed) == kSlotReady) {
        return slot.prof;
    }

    DeviceProfile queried = make_fallback_device_profile_agx(device_id);
    char pci_buf[16]      = {};
    bool transient_err    = false;

    const DeviceProfileQueryFn hook = g_test_query_hook.load(std::memory_order_acquire);
    const bool ok = (hook != nullptr)
                        ? hook(device_id, queried, pci_buf, transient_err)
                        : query_cuda_device_profile(device_id, queried, pci_buf, transient_err);

    if (!ok || transient_err) {
        // Never poison state = kSlotReady on transient capture or probe error.
        return make_fallback_device_profile_agx(device_id);
    }

    pci_buf[sizeof(pci_buf) - 1] = '\0';
    std::memcpy(g_pci_bus_ids[device_id].bus_id, pci_buf, sizeof(pci_buf));
    slot.prof = queried;
    slot.state.store(kSlotReady, std::memory_order_release);
    return slot.prof;
}

const char* device_profile_pci_bus_id_agx(int device_id) noexcept {
    if (device_id < 0 || device_id >= kDeviceProfileMaxDevices) {
        return "";
    }
    if (g_hot_slots[device_id].state.load(std::memory_order_acquire) != kSlotReady) {
        (void) device_profile_agx(device_id);
        if (g_hot_slots[device_id].state.load(std::memory_order_acquire) != kSlotReady) {
            return "";
        }
    }
    return g_pci_bus_ids[device_id].bus_id;
}

int prewarm_device_profiles_agx() noexcept {
    const DeviceProfileQueryFn hook = g_test_query_hook.load(std::memory_order_acquire);
    if (hook != nullptr) {
        int warmed = 0;
        for (int dev = 0; dev < kDeviceProfileMaxDevices; ++dev) {
            const DeviceProfile p = device_profile_agx(dev);
            if (p.is_initialized()) {
                ++warmed;
            }
        }
        return warmed;
    }

#if STRATA_AGX_CAPTURE_RELAXED_AVAILABLE
    ScopedCaptureRelaxed relax;
    int count = 0;
    const cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        return 0;
    }
    const int n = count > kDeviceProfileMaxDevices ? kDeviceProfileMaxDevices : count;
    int warmed  = 0;
    for (int dev = 0; dev < n; ++dev) {
        const DeviceProfile p = device_profile_agx(dev);
        if (p.is_initialized()) {
            ++warmed;
        }
    }
    return warmed;
#else
    return 0;
#endif
}

int enforce_pci_bus_id_and_prewarm_device_profiles_agx() noexcept {
    // Enforce PCI_BUS_ID ordering unconditionally when not explicitly overridden by the caller,
    // ensuring consistent multi-GPU ordinals before the first CUDA call or worker spawn.
    if (std::getenv("CUDA_DEVICE_ORDER") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
#else
        setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
#endif
    }
    return prewarm_device_profiles_agx();
}

DevicePolicyOverrides read_device_policy_overrides_from_env_agx() noexcept {
    DevicePolicyOverrides ov{};

    if (is_truthy_env(std::getenv("STRATA_DEVICE_PROFILE_DISABLE_AUTO"))) {
        ov.disable_auto = true;
    }
    if (const char* def_env = std::getenv("STRATA_DEFAULTS")) {
        if (std::strcmp(def_env, "026") == 0) {
            ov.disable_auto = true;
        }
    }

    ov.l2_hot_arena_opt_in = is_truthy_env(std::getenv("STRATA_L2_HOT_ARENA"));

    int32_t ntl_val = 0;
    if (const char* canon = std::getenv("STRATA_GDN_TC_TILES_PER_HEAD"); canon != nullptr && canon[0] != '\0') {
        if (parse_int32_env(canon, ntl_val)) {
            ov.gdn_tc_tiles_per_head_override = ntl_val;
        }
    } else if (const char* legacy = std::getenv("STRATA_GDN_TC_NTL"); legacy != nullptr && legacy[0] != '\0') {
        if (!g_warned_legacy_ntl_env.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] deprecated env: STRATA_GDN_TC_NTL -> use STRATA_GDN_TC_TILES_PER_HEAD\n");
        }
        if (parse_int32_env(legacy, ntl_val)) {
            ov.gdn_tc_tiles_per_head_override = ntl_val;
        }
    }

    return ov;
}

DevicePolicy device_policy_agx(int device_id) noexcept {
    return derive_device_policy_agx(device_profile_agx(device_id),
                                    read_device_policy_overrides_from_env_agx());
}

void device_profile_reset_for_tests_agx() noexcept {
    g_test_query_hook.store(nullptr, std::memory_order_release);
    g_warned_legacy_ntl_env.store(false, std::memory_order_relaxed);
    for (int i = 0; i < kDeviceProfileMaxDevices; ++i) {
        std::lock_guard<std::mutex> lk(g_init_mu[i].mu);
        g_hot_slots[i].state.store(kSlotEmpty, std::memory_order_relaxed);
        g_hot_slots[i].prof = make_fallback_device_profile_agx(i);
        std::memset(g_pci_bus_ids[i].bus_id, 0, sizeof(g_pci_bus_ids[i].bus_id));
    }
}

void device_profile_set_query_hook_for_tests_agx(DeviceProfileQueryFn fn) noexcept {
    g_test_query_hook.store(fn, std::memory_order_release);
}

}  // namespace strata::agx
