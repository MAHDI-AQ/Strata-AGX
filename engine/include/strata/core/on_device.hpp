#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include <cuda_runtime.h>
#ifdef STRATA_Q4_OPT
#include <cstdio>
#include <cstdlib>
#endif

namespace strata::core {

#ifdef STRATA_Q4_OPT
/// Opt-in (STRATA_THREAD_LOCAL_CUDA_DEV=1, default 0): cache the active CUDA device in thread-local
/// storage inside OnDevice to eliminate redundant cudaGetDevice/cudaSetDevice driver calls on
/// permanently GPU-pinned threads.
inline bool thread_local_cuda_dev_enabled() noexcept {
    static const bool on = [] {
        const char* q = std::getenv("STRATA_Q4_OPT");
        if (q != nullptr && q[0] == '0') return false;
        const char* v = std::getenv("STRATA_THREAD_LOCAL_CUDA_DEV");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

/// Opt-in debug check (STRATA_VERIFY_TLS_DEV=1, default 0): verify thread-local cached CUDA device
/// against cudaGetDevice() on every OnDevice entry and abort immediately on mismatch.
inline bool verify_tls_cuda_dev_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_VERIFY_TLS_DEV");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

inline int& tls_cuda_dev_slot() noexcept {
    thread_local int g_tls_cuda_dev = -1;
    return g_tls_cuda_dev;
}

inline void tls_cuda_dev_invalidate() noexcept {
    tls_cuda_dev_slot() = -1;
}

inline bool tls_cuda_dev_verify_now(int* out_cached = nullptr, int* out_actual = nullptr) noexcept {
    const int cached = tls_cuda_dev_slot();
    int actual = -1;
    const bool ok = (cudaGetDevice(&actual) == cudaSuccess);
    if (out_cached) *out_cached = cached;
    if (out_actual) *out_actual = actual;
    if (!ok) return false;
    return cached < 0 || cached == actual;
}

inline cudaError_t tls_cuda_set_device(int device) noexcept {
    if (!thread_local_cuda_dev_enabled()) return cudaSetDevice(device);
    if (device < 0) return cudaSetDevice(device);
    int& cached = tls_cuda_dev_slot();
    if (verify_tls_cuda_dev_enabled() && cached >= 0) {
        int actual = -1;
        if (cudaGetDevice(&actual) == cudaSuccess && actual != cached) {
            std::fprintf(stderr,
                         "STRATA_VERIFY_TLS_DEV: tls_cuda_set_device mismatch (cached=%d, actual=%d, target=%d)\n",
                         cached, actual, device);
            std::abort();
        }
    }
    if (cached == device) return cudaSuccess;
    const cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) cached = device;
    else cached = -1;
    return e;
}

/// Unconditional device switch that also re-synchronizes g_tls_cuda_dev.
/// Use on slow/mismatch branches where cudaGetDevice(&cur) already observed cur != target so a stale
/// g_tls_cuda_dev (e.g. after an external raw cudaSetDevice) can never silently elide the switch.
inline cudaError_t tls_cuda_set_device_force(int device) noexcept {
    const cudaError_t e = cudaSetDevice(device);
    if (thread_local_cuda_dev_enabled()) {
        tls_cuda_dev_slot() = (e == cudaSuccess && device >= 0) ? device : -1;
    }
    return e;
}
#endif

struct OnDevice {
    int previous = -1;
    explicit OnDevice(int device) {
#ifdef STRATA_Q4_OPT
        if (thread_local_cuda_dev_enabled()) {
            if (device < 0) return;
            int& cached = tls_cuda_dev_slot();
            if (cached < 0) {
                int cur = 0;
                if (cudaGetDevice(&cur) == cudaSuccess) {
                    cached = cur;
                } else {
                    return;
                }
            } else if (verify_tls_cuda_dev_enabled()) {
                int actual = -1;
                if (cudaGetDevice(&actual) == cudaSuccess && actual != cached) {
                    std::fprintf(stderr,
                                 "STRATA_VERIFY_TLS_DEV: OnDevice mismatch (cached=%d, actual=%d, target=%d)\n",
                                 cached, actual, device);
                    std::abort();
                }
            }
            if (cached != device && cudaSetDevice(device) == cudaSuccess) {
                previous = cached;
                cached = device;
            }
            return;
        }
#endif
        int cur = 0;
        if (device >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != device && cudaSetDevice(device) == cudaSuccess)
            previous = cur;
    }
#ifdef STRATA_Q4_OPT
    ~OnDevice() {
        if (previous >= 0) {
            if (cudaSetDevice(previous) == cudaSuccess) {
                if (thread_local_cuda_dev_enabled()) tls_cuda_dev_slot() = previous;
            } else if (thread_local_cuda_dev_enabled()) {
                tls_cuda_dev_invalidate();
            }
        }
    }
#else
    ~OnDevice() { if (previous >= 0) cudaSetDevice(previous); }
#endif
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace strata::core
