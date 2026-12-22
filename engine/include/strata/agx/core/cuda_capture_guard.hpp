#pragma once
// RAII helper for temporarily switching CUDA stream-capture mode to Relaxed around one-time
// runtime metadata queries (cudaGetDeviceProperties, cudaFuncGetAttributes, cudaFuncSetAttribute,
// cudaOccupancyMaxActiveClusters) that are capture-unsafe under cudaStreamCaptureModeThreadLocal
// (especially under CUDA 12 lazy module loading). No-op on HIP, SYCL, Metal, and CPU builds.

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(HIP_VERSION) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_ENABLE_HIP) && !defined(GGML_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_USE_SYCL) && !defined(STRATA_ENABLE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    !defined(STRATA_GPU_METAL) && \
    (defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION))
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 10010
#define STRATA_CUDA_CAPTURE_RELAXED_AVAILABLE 1
#else
#define STRATA_CUDA_CAPTURE_RELAXED_AVAILABLE 0
#endif
#else
#define STRATA_CUDA_CAPTURE_RELAXED_AVAILABLE 0
#endif

namespace strata::core {

/// Exchanges the calling thread's CUDA stream capture mode to cudaStreamCaptureModeRelaxed for the
/// lifetime of the scope and restores the previous mode on destruction. Safe to nest.
struct ScopedCaptureRelaxed {
#if STRATA_CUDA_CAPTURE_RELAXED_AVAILABLE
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

#if STRATA_CUDA_CAPTURE_RELAXED_AVAILABLE
/// True if `err` is a CUDA stream-capture error or `stream` is currently in active/invalidated capture.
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

}  // namespace strata::core
