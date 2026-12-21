#pragma once
// Minimal mock <cuda_runtime.h> for CPU-only host unit tests of CUDA RAII wrappers
// (strata/core/on_device.hpp, strata/core/cuda_capture_guard.hpp, strata/core/nv8211.hpp,
// strata/core/rtx30_q4.hpp).

#ifndef CUDART_VERSION
#define CUDART_VERSION 12040
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidDevice = 101,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorStreamCaptureInvalidated = 901,
    cudaErrorStreamCaptureUnjoined = 904,
    cudaErrorStreamCaptureIsolation = 905,
    cudaErrorStreamCaptureImplicit = 906,
};

using cudaStream_t = void*;

enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
};

enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2,
};

enum cudaDeviceAttr {
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
};

struct cudaDeviceProp {
    char name[256] = "NVIDIA GeForce RTX 4090";
    size_t totalGlobalMem = static_cast<size_t>(24ULL) << 30;
    int multiProcessorCount = 128;
    int major = 8;
    int minor = 9;
    int integrated = 0;
};

namespace strata_fake_cuda {

struct State {
    int active_device = 0;
    int get_device_calls = 0;
    int set_device_calls = 0;
    int fail_next_set_device_target = -999;
    cudaError_t last_error = cudaSuccess;
    cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeThreadLocal;
    int exchange_mode_calls = 0;
    bool fail_next_exchange = false;
    cudaStream_t capturing_stream = nullptr;
    cudaStreamCaptureStatus capturing_status = cudaStreamCaptureStatusNone;
    cudaDeviceProp device_prop{};
    int get_props_calls = 0;
    cudaStreamCaptureMode last_get_props_capture_mode = cudaStreamCaptureModeGlobal;
};

inline State& state() noexcept {
    static State s;
    return s;
}

inline void reset() noexcept {
    state() = State{};
}

}  // namespace strata_fake_cuda

inline cudaError_t cudaGetDevice(int* dev) noexcept {
    auto& s = strata_fake_cuda::state();
    ++s.get_device_calls;
    if (!dev) {
        s.last_error = cudaErrorInvalidValue;
        return cudaErrorInvalidValue;
    }
    *dev = s.active_device;
    return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int dev) noexcept {
    auto& s = strata_fake_cuda::state();
    ++s.set_device_calls;
    if (dev < 0 || dev == s.fail_next_set_device_target) {
        s.last_error = cudaErrorInvalidDevice;
        return cudaErrorInvalidDevice;
    }
    s.active_device = dev;
    return cudaSuccess;
}

inline cudaError_t cudaGetLastError() noexcept {
    auto& s = strata_fake_cuda::state();
    const cudaError_t e = s.last_error;
    s.last_error = cudaSuccess;
    return e;
}

inline cudaError_t cudaThreadExchangeStreamCaptureMode(cudaStreamCaptureMode* mode) noexcept {
    auto& s = strata_fake_cuda::state();
    ++s.exchange_mode_calls;
    if (!mode || s.fail_next_exchange) {
        s.fail_next_exchange = false;
        s.last_error = cudaErrorInvalidValue;
        return cudaErrorInvalidValue;
    }
    const cudaStreamCaptureMode prev = s.capture_mode;
    s.capture_mode = *mode;
    *mode = prev;
    return cudaSuccess;
}

inline cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* status) noexcept {
    auto& s = strata_fake_cuda::state();
    if (!status) {
        s.last_error = cudaErrorInvalidValue;
        return cudaErrorInvalidValue;
    }
    if (stream != nullptr && stream == s.capturing_stream) {
        *status = s.capturing_status;
    } else {
        *status = cudaStreamCaptureStatusNone;
    }
    return cudaSuccess;
}

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev) noexcept {
    auto& s = strata_fake_cuda::state();
    ++s.get_props_calls;
    s.last_get_props_capture_mode = s.capture_mode;
    if (!prop || dev < 0) {
        s.last_error = cudaErrorInvalidDevice;
        return cudaErrorInvalidDevice;
    }
    *prop = s.device_prop;
    return cudaSuccess;
}

inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int dev) noexcept {
    auto& s = strata_fake_cuda::state();
    if (!value || dev < 0) {
        s.last_error = cudaErrorInvalidDevice;
        return cudaErrorInvalidDevice;
    }
    if (attr == cudaDevAttrComputeCapabilityMajor) *value = s.device_prop.major;
    else if (attr == cudaDevAttrComputeCapabilityMinor) *value = s.device_prop.minor;
    else if (attr == cudaDevAttrMultiProcessorCount) *value = s.device_prop.multiProcessorCount;
    else *value = 0;
    return cudaSuccess;
}
