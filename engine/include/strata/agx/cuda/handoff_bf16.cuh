// include/strata/agx/cuda/handoff_bf16.cuh - Vectorized BF16 / Q8_0 Inter-Stage Decode Activation Handoff (B-09).
// Note: lossy HANDOFF_FP8 is intentionally omitted.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cuda {

/// Quantize `count` FP32 elements into IEEE BF16 (`uint16_t` bit pattern, round-to-nearest-even) on `stream`.
void pack_activations_bf16(const float* src, uint16_t* dst, int64_t count, void* stream);

/// Expand `count` IEEE BF16 (`uint16_t` bit pattern) elements back to FP32 on `stream`.
void unpack_activations_bf16(const uint16_t* src, float* dst, int64_t count, void* stream);

#if (defined(STRATA_AGX_EXT) || defined(STRATA_Q4_OPT)) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
constexpr int64_t kHandoffQ8BlockElems = 32;
constexpr size_t kHandoffQ8BlockBytes = 34;  // 2-byte IEEE fp16 scale + 32 int8 quants

inline size_t handoff_q8_row_bytes(int64_t D) noexcept {
    return static_cast<size_t>(D / kHandoffQ8BlockElems) * kHandoffQ8BlockBytes;
}

/// Quantize `count` FP32 elements (must be a multiple of 32) into Block-32 Q8_0 (34 B / 32 elems) on `stream`.
void pack_activations_q8_0(const float* src, uint8_t* dst, int64_t count, void* stream);

/// Expand `count` Block-32 Q8_0 elements (must be a multiple of 32) back to FP32 on `stream`.
void unpack_activations_q8_0(const uint8_t* src, float* dst, int64_t count, void* stream);
#endif

}  // namespace strata::kernels::cuda
