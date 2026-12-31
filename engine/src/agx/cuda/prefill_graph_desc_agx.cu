// src/agx/cuda/prefill_graph_desc_agx.cu - Zero-reg-spill (<5 us) device descriptor & QSA step update kernels.
//
// Strictly standalone -rdc=false CUDA sidecar TU compiled for sm_86;sm_89.
// All kernel arguments are passed as scalars (never dynamically indexed local arrays or by-value
// structs with pointer escapes) to guarantee STACK=0, LOCAL=0, SHARED=0, REG<=16 across sm_86/sm_89.

#include "strata/agx/prefill_graph_capture.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::agx::cuda {
namespace {

__global__ void __launch_bounds__(32, 1)
prefill_graph_desc_update_kernel(
    PrefillChunkDesc* __restrict__ dst,
    int64_t  pos0,
    int32_t  seq_len,
    int32_t  stage_id,
    uint64_t kv_block_table_ptr,
    uint64_t gdn_state_ptr,
    uint64_t lora_scale_epoch,
    uint64_t desc_seq,
    uint16_t kv_mode,
    uint16_t has_handoff,
    int32_t  qsa_idx_block,
    int32_t  qsa_idx_top_k,
    int32_t  flags) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        dst->pos0               = pos0;
        dst->kv_block_table_ptr = kv_block_table_ptr;
        dst->gdn_state_ptr      = gdn_state_ptr;
        dst->lora_scale_epoch   = lora_scale_epoch;
        dst->desc_seq           = desc_seq;
        dst->seq_len            = seq_len;
        dst->stage_id           = stage_id;
        dst->qsa_idx_block      = qsa_idx_block;
        dst->qsa_idx_top_k      = qsa_idx_top_k;
        dst->kv_mode            = kv_mode;
        dst->has_handoff        = has_handoff;
        dst->flags              = flags;
    }
}

__global__ void __launch_bounds__(256, 4)
prefill_graph_desc_and_steps_update_kernel(
    PrefillChunkDesc* __restrict__ dst,
    int32_t* __restrict__ steps_dev,
    int64_t  pos0,
    int32_t  seq_len,
    int32_t  stage_id,
    uint64_t kv_block_table_ptr,
    uint64_t gdn_state_ptr,
    uint64_t lora_scale_epoch,
    uint64_t desc_seq,
    uint16_t kv_mode,
    uint16_t has_handoff,
    int32_t  qsa_idx_block,
    int32_t  qsa_idx_top_k,
    int32_t  flags) {
    const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid == 0 && dst != nullptr) {
        dst->pos0               = pos0;
        dst->kv_block_table_ptr = kv_block_table_ptr;
        dst->gdn_state_ptr      = gdn_state_ptr;
        dst->lora_scale_epoch   = lora_scale_epoch;
        dst->desc_seq           = desc_seq;
        dst->seq_len            = seq_len;
        dst->stage_id           = stage_id;
        dst->qsa_idx_block      = qsa_idx_block;
        dst->qsa_idx_top_k      = qsa_idx_top_k;
        dst->kv_mode            = kv_mode;
        dst->has_handoff        = has_handoff;
        dst->flags              = flags;
    }
    if (steps_dev != nullptr && tid < seq_len) {
        const int64_t pos   = pos0 + static_cast<int64_t>(tid);
        const int64_t n_kv  = pos + 1;
        const int64_t blk   = (qsa_idx_block > 0) ? static_cast<int64_t>(qsa_idx_block) : 4ll;
        const int64_t max_w = static_cast<int64_t>(qsa_idx_top_k) + blk - 1;
        const int64_t n_bid = n_kv / blk;
        const int64_t width = (n_kv < max_w) ? n_kv : max_w;
        if ((reinterpret_cast<uintptr_t>(steps_dev) & 15u) == 0u) {
            int4 rec;
            rec.x = static_cast<int32_t>(pos);
            rec.y = static_cast<int32_t>(n_kv);
            rec.z = static_cast<int32_t>(n_bid);
            rec.w = static_cast<int32_t>(width);
            reinterpret_cast<int4*>(steps_dev)[tid] = rec;
        } else {
            int32_t* out = steps_dev + static_cast<size_t>(tid) * 4u;
            out[0] = static_cast<int32_t>(pos);
            out[1] = static_cast<int32_t>(n_kv);
            out[2] = static_cast<int32_t>(n_bid);
            out[3] = static_cast<int32_t>(width);
        }
    }
}

}  // namespace

bool prefill_graph_desc_alloc_agx(int device, PrefillChunkDesc** d_desc_out, void* stream) noexcept {
    if (d_desc_out == nullptr) return false;
    *d_desc_out = nullptr;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    // Strict capture guard: NEVER call cudaMalloc / cudaMemsetAsync while stream is capturing.
    if (cs != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const strata::core::OnDevice on(device);
    PrefillChunkDesc* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), sizeof(PrefillChunkDesc)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaMemsetAsync(p, 0, sizeof(PrefillChunkDesc), cs) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(p);
        return false;
    }
    *d_desc_out = p;
    return true;
}

void prefill_graph_desc_free_agx(int device, PrefillChunkDesc*& d_desc) noexcept {
    if (d_desc == nullptr) return;
    const strata::core::OnDevice on(device);
    (void) cudaDeviceSynchronize();
    (void) cudaFree(d_desc);
    d_desc = nullptr;
    (void) cudaGetLastError();
}

bool prefill_graph_desc_update_agx(
    PrefillChunkDesc* d_desc,
    const PrefillChunkDesc& h,
    void* stream) noexcept {
    if (d_desc == nullptr) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    prefill_graph_desc_update_kernel<<<1, 1, 0, cs>>>(
        d_desc,
        h.pos0,
        h.seq_len,
        h.stage_id,
        h.kv_block_table_ptr,
        h.gdn_state_ptr,
        h.lora_scale_epoch,
        h.desc_seq,
        h.kv_mode,
        h.has_handoff,
        h.qsa_idx_block,
        h.qsa_idx_top_k,
        h.flags);
    if (cudaPeekAtLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool prefill_graph_desc_and_steps_update_agx(
    PrefillChunkDesc* d_desc,
    const PrefillChunkDesc& h,
    int32_t* d_steps,
    void* stream) noexcept {
    if (d_desc == nullptr && d_steps == nullptr) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (d_steps == nullptr || h.seq_len <= 0) {
        return prefill_graph_desc_update_agx(d_desc, h, stream);
    }
    if ((reinterpret_cast<uintptr_t>(d_steps) & 3u) != 0u) {
        return false;
    }
    constexpr int32_t kThreads = 256;
    const int32_t blocks = (h.seq_len + kThreads - 1) / kThreads;
    prefill_graph_desc_and_steps_update_kernel<<<blocks, kThreads, 0, cs>>>(
        d_desc,
        d_steps,
        h.pos0,
        h.seq_len,
        h.stage_id,
        h.kv_block_table_ptr,
        h.gdn_state_ptr,
        h.lora_scale_epoch,
        h.desc_seq,
        h.kv_mode,
        h.has_handoff,
        h.qsa_idx_block,
        h.qsa_idx_top_k,
        h.flags);
    if (cudaPeekAtLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace strata::agx::cuda
