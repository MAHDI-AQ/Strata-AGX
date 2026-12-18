// src/mgpu/device_guard.cpp - DeviceGuard (GPU builds).
#include "strata/mgpu/device_guard.hpp"

#include "rt.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/on_device.hpp"
#endif

namespace strata::mgpu {

int DeviceGuard::current() {
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
    return d;
}

int DeviceGuard::count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    return n;
}

DeviceGuard::DeviceGuard(int ordinal) {
    prev_ = current();
    if (prev_ == ordinal) { ok_ = true; return; }
#ifdef STRATA_Q4_OPT
    const cudaError_t e = strata::core::tls_cuda_set_device(ordinal);
#else
    const cudaError_t e = cudaSetDevice(ordinal);
#endif
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        err_ = cudaGetErrorString(e);
        return;
    }
    ok_ = true;
    switched_ = prev_ >= 0;   // no previous device to go back to when the runtime had none current
}

DeviceGuard::~DeviceGuard() {
#ifdef STRATA_Q4_OPT
    if (ok_ && switched_) (void) strata::core::tls_cuda_set_device(prev_);
#else
    if (ok_ && switched_) (void) cudaSetDevice(prev_);
#endif
}

}  // namespace strata::mgpu
