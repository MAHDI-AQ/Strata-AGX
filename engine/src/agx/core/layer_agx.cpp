// src/agx/core/layer_agx.cpp - Opaque extension deleters + NativeDense Q8_0 LoRA boot promotion.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/lora_promote_q8.hpp"
#include "strata/agx/lora_runtime.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstring>
#include <string>

namespace strata::agx {

namespace {

int current_device_cc_major_agx(int device) noexcept {
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
    }
    static constexpr int kMaxDevs = 16;
    static std::atomic<int> cached_maj[kMaxDevs]{};
    if (device >= 0 && device < kMaxDevs) {
        const int c = cached_maj[device].load(std::memory_order_relaxed);
        if (c > 0) return c;
    }
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    if (device >= 0 && device < kMaxDevs && maj > 0) {
        cached_maj[device].store(maj, std::memory_order_relaxed);
    }
    return maj;
}

// Fail closed to FP32 idx_pooled unless Zero-Shadow is enabled, fast block selection & native QSA
// indexer are active (preventing unhooked FP32 qsa_index_step / indexer_key_append OOB), and the
// target device supports Ampere+ IMMA/HMMA (cc >= 80).
bool qsa_zs_inplace_active_for_device_agx(int device) noexcept {
    if (env().qsa_indexer_tc_zeroshadow <= kQsaZsOff) return false;
    if (!strata::kernels::native_qsa_indexer_enabled()) return false;
    try {
        std::string why;
        if (!strata::core::layer_verify_compatible(why)) return false;
    } catch (...) {
        return false;
    }
    return current_device_cc_major_agx(device) >= 8;
}

}  // namespace

struct SessionExt {
    bool ple_vram_attached = false;
};

struct QsaStateExt {
    uint64_t page_epoch = 0;
};

struct NativeHeadExt {
    bool zero_dram_ready = false;
};

template <> void ExtDeleter<SessionExt>::operator()(SessionExt* p) const noexcept { delete p; }
template <> void ExtDeleter<QsaStateExt>::operator()(QsaStateExt* p) const noexcept { delete p; }
template <> void ExtDeleter<NativeHeadExt>::operator()(NativeHeadExt* p) const noexcept { delete p; }

bool native_dense_will_lora_promote_q8_agx(const std::string& tensor_name, int ggml_type,
                                           int in_dim, int out_dim) noexcept {
    if (!env().lora_promote_q8 || !LoraRuntime::instance().loaded() ||
        !LoraRuntime::instance().static_merged_enabled()) {
        return false;
    }
    if (ggml_type == 30 || in_dim <= 0 || out_dim <= 0 || (in_dim % 32) != 0) return false;
    int blk_elems = 0, blk_bytes = 0;
    if (!lora_promote_type_geometry(ggml_type, blk_elems, blk_bytes) ||
        blk_elems <= 0 || (in_dim % blk_elems) != 0) {
        return false;
    }
    int64_t layer = -1;
    strata::kernels::LoopTarget tgt = strata::kernels::LoopTarget::kCount;
    if (!parse_lora_dense_target(tensor_name, layer, tgt)) return false;

    const float* a = nullptr;
    const float* b_eff = nullptr;
    int rank = 0;
    return LoraRuntime::instance().host_matrix_view(layer, tgt, in_dim, out_dim, &a, &b_eff, &rank);
}

bool native_dense_try_lora_promote_q8_agx(const std::string& tensor_name, int ggml_type,
                                          const void* src_host, int in_dim, int out_dim,
                                          int device, std::vector<uint8_t>& out_q8_0,
                                          int64_t& layer_out, strata::kernels::LoopTarget& tgt_out) {
    out_q8_0.clear();
    if (!env().lora_promote_q8 || !LoraRuntime::instance().loaded() ||
        !LoraRuntime::instance().static_merged_enabled()) {
        return false;
    }
    if (ggml_type == 30) return false;  // BF16 weights handled in prepare_stage()
    if (!parse_lora_dense_target(tensor_name, layer_out, tgt_out)) return false;

    const float* a = nullptr;
    const float* b_eff = nullptr;
    int rank = 0;
    if (!LoraRuntime::instance().host_matrix_view(layer_out, tgt_out, in_dim, out_dim, &a, &b_eff, &rank)) {
        return false;
    }
    out_q8_0 = q8_0_merge_quantized_host(ggml_type, src_host, in_dim, out_dim, a, b_eff, rank);
    if (out_q8_0.empty()) return false;

    std::vector<uint8_t> base_q8;
    if (ggml_type == 8) {
        // Original tensor is already Q8_0: keep bitwise-exact copy for zero-drift vision bypass.
        base_q8.resize(out_q8_0.size());
        std::memcpy(base_q8.data(), src_host, out_q8_0.size());
    } else {
        base_q8 = q8_0_merge_quantized_host(ggml_type, src_host, in_dim, out_dim, nullptr, nullptr, 0);
    }
    LoraRuntime::instance().mark_premerged_with_swap(device, layer_out, tgt_out,
                                                     std::move(base_q8), out_q8_0);
    return true;
}

bool lora_q8_packed_vram_ok_agx(uint64_t need_bytes) noexcept {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return lora_q8_packed_headroom_ok(static_cast<uint64_t>(free_b), need_bytes);
}

void qsa_indexer_tc_release_pooled_agx(const float* pooled) noexcept {
    if (pooled == nullptr) return;
    cuda::qsa_zs_unregister_inplace(pooled);
    cuda::qsa_indexer_tc_release_pooled(pooled);
}

void qsa_indexer_tc_zero_pooled_agx(const float* pooled, void* stream) noexcept {
    if (pooled == nullptr || env().qsa_indexer_tc == kQsaTcOff) return;
    cuda::qsa_indexer_tc_on_zero_pooled(pooled, stream);
}

void qsa_indexer_tc_resync_pooled_agx(const float* pooled, int64_t row_begin, int64_t row_count,
                                      void* stream, bool sync_stream) noexcept {
    if (pooled == nullptr || row_count <= 0 || env().qsa_indexer_tc == kQsaTcOff) return;
    cuda::qsa_indexer_tc_on_resync_pooled(pooled, row_begin, row_count, stream, sync_stream);
}

int64_t qsa_indexer_tc_inplace_row_bytes_agx(int64_t pooled_rows, int64_t idx_dim, bool idx_vmm,
                                             bool shared_idx, bool e12_on, int64_t ring_cells) noexcept {
    const int zm = env().qsa_indexer_tc_zeroshadow;
    if (zm <= kQsaZsOff || idx_vmm || shared_idx || e12_on || ring_cells != 0 ||
        pooled_rows <= 2 || idx_dim != kQsaTcIdxDim ||
        !qsa_zs_inplace_active_for_device_agx(-1)) {
        return idx_dim * static_cast<int64_t>(sizeof(float));
    }
    return static_cast<int64_t>((zm == kQsaZsFp16) ? kQsaZsFp16RowBytes : kQsaZsInt8RowBytes);
}

void qsa_indexer_tc_register_inplace_agx(const float* pooled, int64_t pooled_rows, int device) noexcept {
    const int zm = env().qsa_indexer_tc_zeroshadow;
    if (zm <= kQsaZsOff || pooled == nullptr || pooled_rows <= 2 ||
        !qsa_zs_inplace_active_for_device_agx(device)) {
        return;
    }
    cuda::qsa_zs_register_inplace(pooled, pooled_rows, device, zm);
}

size_t qsa_indexer_tc_pooled_row_bytes_for_ptr_agx(const float* pooled, size_t default_row_bytes) noexcept {
    return cuda::qsa_zs_row_bytes_for_ptr(pooled, default_row_bytes);
}

int qsa_indexer_tc_snapshot_tag_agx(const float* pooled) noexcept {
    return cuda::qsa_zs_snapshot_tag_for_ptr(pooled);
}

bool qsa_indexer_tc_write_inplace_dead_row_agx(float* pooled, int64_t row, const float* dead_src,
                                               bool src_is_host, void* stream, bool sync_stream) noexcept {
    return cuda::qsa_zs_write_inplace_dead_row(pooled, row, dead_src, src_is_host, stream, sync_stream);
}

}  // namespace strata::agx
