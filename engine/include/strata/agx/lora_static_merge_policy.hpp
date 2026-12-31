#pragma once
// include/strata/agx/lora_static_merge_policy.hpp - Pure-C++ policy & dual-swap helpers for
// static-merged PEFT LoRA dense projections (packed Q8_0 decode copies, L2HotArena narrowing,
// and lazy GPU delta allocation).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::agx {

/// Minimum free VRAM headroom preserved when allocating per-matrix separate STRATA_Q8_PACKED=1
/// copies for LoRA-promoted Q8_0 dense projections (keeps GGUF blocks intact; never in-place).
inline constexpr uint64_t kLoraQ8PackedHeadroomBytes = 600ull << 20;

/// Narrow L2HotArena exclusion: only exclude non-Q8_0 promoted tensors whose promoted Q8_0 size
/// exceeds the source GGUF tensor size. Native Q8_0 (`ggml_type == 8`) has identical byte size
/// (`q8b == mb`) and stays eligible for L2HotArena placement.
inline constexpr bool lora_l2_hot_arena_exclude(bool will_lora_promote, int ggml_type) noexcept {
    return will_lora_promote && ggml_type != 8;
}

/// Overflow-safe VRAM headroom check: `free_bytes > need_bytes + headroom_bytes`.
inline constexpr bool lora_q8_packed_headroom_ok(
    uint64_t free_bytes,
    uint64_t need_bytes,
    uint64_t headroom_bytes = kLoraQ8PackedHeadroomBytes) noexcept {
    return need_bytes <= free_bytes && (free_bytes - need_bytes) > headroom_bytes;
}

/// Decide whether a LoRA-promoted dense tensor is eligible for a separate STRATA_Q8_PACKED=1
/// planar decode copy while keeping its GGUF blocks intact (never in-place).
/// When already reserved inside L2HotArena or a preallocated DenseArena, zero new VRAM is needed;
/// for per-matrix allocations, requires `free_bytes > need_bytes + headroom_bytes` (600 MiB).
inline constexpr bool lora_q8_packed_copy_eligible(
    int ggml_type,
    bool is_ple_key,
    bool do_inplace,
    bool packed_enabled,
    bool packed_shape_eligible,
    bool inplace_enabled_for_shape,
    bool in_l2_hot_pack,
    bool arena_preallocated,
    uint64_t free_bytes,
    uint64_t need_bytes,
    uint64_t headroom_bytes = kLoraQ8PackedHeadroomBytes) noexcept {
    if (ggml_type != 8 || is_ple_key || do_inplace) return false;
    if (!packed_enabled || !packed_shape_eligible || inplace_enabled_for_shape) return false;
    if (in_l2_hot_pack || arena_preallocated) return true;
    return lora_q8_packed_headroom_ok(free_bytes, need_bytes, headroom_bytes);
}

/// Return non-null separate packed device pointer iff lookup found a distinct (non-inplace)
/// STRATA_Q8_PACKED=1 copy whose shape matches `(expected_in_dim, expected_out_dim)`.
inline void* lora_resolve_separate_packed_ptr(
    const void* gguf_dev_ptr,
    bool lookup_found,
    const void* packed_qs_ptr,
    int packed_in_dim,
    int packed_out_dim,
    int expected_in_dim,
    int expected_out_dim) noexcept {
    if (!lookup_found || gguf_dev_ptr == nullptr || packed_qs_ptr == nullptr) return nullptr;
    if (packed_qs_ptr == gguf_dev_ptr) return nullptr;  // Never alias an in-place packed buffer.
    if (packed_in_dim != expected_in_dim || packed_out_dim != expected_out_dim) return nullptr;
    return const_cast<void*>(packed_qs_ptr);
}

struct LoraGpuDeltaAllocPolicy {
    bool upload_pairs_eagerly = false;
    bool alloc_scratch_eagerly = false;
};

/// Decide whether `prepare_stage()` should eagerly upload GPU `(d_a, d_b_unit)` pairs and
/// allocate `d_mid_scratch`. When static merge is active without `STRATA_LORA_EXACT_BASE=1`
/// and `online_only_count == 0`, defer GPU allocations until a non-default non-zero `req_scale`.
inline constexpr LoraGpuDeltaAllocPolicy lora_stage_eager_gpu_policy(
    bool static_merge_active, bool exact_base_mode, int online_only_count) noexcept {
    const bool eager = !static_merge_active || exact_base_mode || online_only_count > 0;
    return LoraGpuDeltaAllocPolicy{eager, eager};
}

/// Decide whether a request-scale transition requires lazy GPU `(d_a, d_b_unit)` + scratch upload.
/// Default scale and vision `scale=0.0` swap precomputed weight slabs directly without GPU LoRA pairs.
inline bool lora_scale_requires_lazy_gpu_alloc(
    float req_scale, float default_scale, bool static_merge_active, bool exact_base_mode) noexcept {
    if (exact_base_mode || !static_merge_active) return true;
    const bool is_default = std::fabs(req_scale - default_scale) <= 1e-6f;
    const bool is_zero    = std::fabs(req_scale) <= 1e-6f;
    return !is_default && !is_zero;
}

/// Pure-C++ planar Q8_0 repack matching `native_q8_0_pack_host`:
/// GGUF Q8_0 blocks (`[2B fp16 d, 32B int8 qs] * n_blocks`) ->
/// `[qs plane: n_out * n_in int8]` followed by `[d plane: n_out * (n_in / 32) * 2B fp16]`.
inline bool lora_pack_q8_0_gguf_to_planes(const void* gguf_blocks, void* out_planes,
                                          int n_in, int n_out) noexcept {
    if (gguf_blocks == nullptr || out_planes == nullptr ||
        n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) {
        return false;
    }
    const size_t n_blocks = static_cast<size_t>(n_in / 32) * static_cast<size_t>(n_out);
    const auto* src = static_cast<const uint8_t*>(gguf_blocks);
    auto* qs_dst = static_cast<uint8_t*>(out_planes);
    auto* d_dst = qs_dst + static_cast<size_t>(n_in) * static_cast<size_t>(n_out);
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * 34u;
        std::memcpy(d_dst + b * 2u, blk, 2u);
        std::memcpy(qs_dst + b * 32u, blk + 2u, 32u);
    }
    return true;
}

struct LoraDualSwapSlotView {
    void*  dev_ptr = nullptr;
    void*  packed_dev_ptr = nullptr;
    size_t offset = 0;
    size_t nbytes = 0;
    int    in_dim = 0;
    int    out_dim = 0;
    bool   is_q8 = true;
};

/// Execute a dual-buffer weight swap for one slot:
///   1. Copy GGUF/BF16 weights to `slot.dev_ptr` via `copy_primary(dst, src, nbytes, is_d2d)`.
///   2. If `slot.packed_dev_ptr != nullptr && slot.is_q8 && h_src != nullptr`, repack GGUF blocks
///      from `h_src + slot.offset` into `packed_tmp` and upload to `slot.packed_dev_ptr`.
/// Returns true iff `packed_dev_ptr` was also updated.
template <typename CopyPrimaryFn, typename PackFn, typename CopyPackedFn>
inline bool lora_apply_dual_swap_slot(const LoraDualSwapSlotView& slot,
                                      const uint8_t* d_src,
                                      const uint8_t* h_src,
                                      std::vector<uint8_t>& packed_tmp,
                                      CopyPrimaryFn&& copy_primary,
                                      PackFn&& pack_fn,
                                      CopyPackedFn&& copy_packed) {
    if (slot.dev_ptr == nullptr || slot.nbytes == 0u) return false;
    if (d_src != nullptr) {
        copy_primary(slot.dev_ptr, d_src + slot.offset, slot.nbytes, true);
    } else if (h_src != nullptr) {
        copy_primary(slot.dev_ptr, h_src + slot.offset, slot.nbytes, false);
    } else {
        return false;
    }
    if (slot.packed_dev_ptr != nullptr && slot.is_q8 && h_src != nullptr &&
        slot.in_dim > 0 && slot.out_dim > 0 && (slot.in_dim % 32) == 0 &&
        static_cast<uint64_t>(slot.nbytes) ==
            static_cast<uint64_t>(slot.in_dim / 32) * static_cast<uint64_t>(slot.out_dim) * 34ull) {
        packed_tmp.resize(slot.nbytes);
        pack_fn(h_src + slot.offset, packed_tmp.data(), slot.in_dim, slot.out_dim);
        copy_packed(slot.packed_dev_ptr, packed_tmp.data(), slot.nbytes);
        return true;
    }
    return false;
}

}  // namespace strata::agx
