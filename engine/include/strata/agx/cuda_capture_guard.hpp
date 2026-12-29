#pragma once
// include/strata/agx/cuda_capture_guard.hpp - RAII CUDA stream-capture Relaxed mode guard.
//
// Safely brackets metadata queries (cudaGetDeviceProperties, cudaDeviceCanAccessPeer,
// cudaFuncGetAttributes, cudaFuncSetAttribute) that fail under cudaStreamCaptureModeThreadLocal.
// Strata-AGX CUDA capture guard sidecar.

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(HIP_VERSION) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_ENABLE_HIP) && !defined(GGML_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_USE_SYCL) && !defined(STRATA_ENABLE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    !defined(STRATA_GPU_METAL) && \
    (defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION) || defined(STRATA_AGX_EXT))
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_AGX_CAPTURE_RELAXED_AVAILABLE 1
#else
#define STRATA_AGX_CAPTURE_RELAXED_AVAILABLE 0
#endif
#else
#define STRATA_AGX_CAPTURE_RELAXED_AVAILABLE 0
#endif

namespace strata::agx {

struct ScopedCaptureRelaxed {
#if STRATA_AGX_CAPTURE_RELAXED_AVAILABLE
    cudaStreamCaptureMode prev_mode_ = cudaStreamCaptureModeRelaxed;
    bool swapped_ = false;

    ScopedCaptureRelaxed() noexcept {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
            prev_mode_ = mode;
            swapped_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }

    ~ScopedCaptureRelaxed() noexcept {
        if (swapped_) {
            cudaStreamCaptureMode restore = prev_mode_;
            if (cudaThreadExchangeStreamCaptureMode(&restore) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
    }
#else
    ScopedCaptureRelaxed() noexcept = default;
    ~ScopedCaptureRelaxed() noexcept = default;
#endif
    ScopedCaptureRelaxed(const ScopedCaptureRelaxed&) = delete;
    ScopedCaptureRelaxed& operator=(const ScopedCaptureRelaxed&) = delete;
};

#if STRATA_AGX_CAPTURE_RELAXED_AVAILABLE
inline bool cuda_is_capture_error(cudaError_t err, cudaStream_t stream) noexcept {
    if (err == cudaErrorStreamCaptureInvalidated || err == cudaErrorStreamCaptureUnsupported ||
        err == cudaErrorStreamCaptureUnjoined || err == cudaErrorStreamCaptureIsolation ||
        err == cudaErrorStreamCaptureImplicit) {
        return true;
    }
    if (stream != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            return true;
        }
        (void) cudaGetLastError();
    }
    return false;
}
#endif

}  // namespace strata::agx
