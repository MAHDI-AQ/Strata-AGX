// include/strata/agx/gdn_transposed_zbarrier.hpp - FP32 transposed zero-barrier GDN decode
// (`STRATA_GDN_STATE_TRANSPOSED=1`, default 0 -> upstream path).
// Preserves FP32 recurrent state in `S[hv][dv][dk]` layout (4 B contiguous along dk for float4 loads;
// identical byte footprint to legacy layout, trailing conv history unchanged).
// Pass 1: 0 B SMEM, 0 BAR.SYNC, 512*G CTAs, 0 B ptxas reg-spills.
// Pass 2: 128-thread RMSNorm(128) + sigmoid/SiLU + optional Q8_1 (skipped on state_only commit).
// Boundary guard performs 1-shot GPU/CPU transpose so `.strata-conv` stays v1-compatible.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels {
struct GdnGroups;
}  // namespace strata::kernels

namespace strata::agx {

inline std::atomic<int>& gdn_state_transposed_cache_agx() noexcept {
    static std::atomic<int> s_state{-1};  // -1 = uninitialized, 0 = off, 1 = on
    return s_state;
}

/// Runtime opt-in flag (`STRATA_GDN_STATE_TRANSPOSED=1`, default false).
inline bool gdn_state_transposed_enabled_agx() noexcept {
    auto& st = gdn_state_transposed_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_GDN_STATE_TRANSPOSED");
        v = (e != nullptr && e[0] == '1' && e[1] == '\0') ? 1 : 0;
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

/// Test-only helper to reload `STRATA_GDN_STATE_TRANSPOSED` after `setenv` / `unsetenv`.
inline void gdn_state_transposed_reset_for_tests_agx() noexcept {
    gdn_state_transposed_cache_agx().store(-1, std::memory_order_release);
}

/// CPU host transpose of serialized GDN checkpoint bytes (all layers, preserving trailing conv history).
/// - `to_transposed == true`:  legacy `[dk][hv][dv]` -> transposed `[hv][dv][dk]` (on `.strata-conv` load).
/// - `to_transposed == false`: transposed `[hv][dv][dk]` -> legacy `[dk][hv][dv]` (on `.strata-conv` save).
/// Header-only with zero CUDA dependency so `strata_core` & CPU-only builds link cleanly.
inline bool gdn_host_transpose_bytes_agx(uint8_t* dst, const uint8_t* src, size_t n_bytes,
                                         int64_t S, int64_t h_v, int64_t d_conv, int64_t conv_channels,
                                         bool to_transposed) noexcept {
    if (n_bytes == 0u) return true;
    if (dst == nullptr || src == nullptr || dst == src) return false;
    if (S != 128 || h_v <= 0 || d_conv < 1 || conv_channels < 0) return false;
    const size_t state_floats = static_cast<size_t>(S) * static_cast<size_t>(h_v) * static_cast<size_t>(S);
    const size_t conv_floats = static_cast<size_t>(d_conv - 1) * static_cast<size_t>(conv_channels);
    const size_t layer_floats = state_floats + conv_floats;
    const size_t layer_bytes = layer_floats * sizeof(float);
    if (layer_bytes == 0u || (n_bytes % layer_bytes) != 0u) return false;

    const size_t n_layers = n_bytes / layer_bytes;
    const size_t uS = static_cast<size_t>(S);
    const size_t uHV = static_cast<size_t>(h_v);
    const size_t conv_bytes = conv_floats * sizeof(float);

    for (size_t l = 0; l < n_layers; ++l) {
        const uint8_t* sl_src = src + l * layer_bytes;
        uint8_t* sl_dst = dst + l * layer_bytes;
        const float* f_src = reinterpret_cast<const float*>(sl_src);
        float* f_dst = reinterpret_cast<float*>(sl_dst);
        if (to_transposed) {
            for (size_t dk = 0; dk < uS; ++dk) {
                for (size_t hv = 0; hv < uHV; ++hv) {
                    const float* srow = f_src + (dk * uHV + hv) * uS;
                    float* dbase = f_dst + hv * (uS * uS) + dk;
                    for (size_t dv = 0; dv < uS; ++dv) {
                        dbase[dv * uS] = srow[dv];
                    }
                }
            }
        } else {
            for (size_t hv = 0; hv < uHV; ++hv) {
                for (size_t dv = 0; dv < uS; ++dv) {
                    const float* srow = f_src + (hv * uS + dv) * uS;
                    float* dbase = f_dst + hv * uS + dv;
                    const size_t dk_stride = uHV * uS;
                    for (size_t dk = 0; dk < uS; ++dk) {
                        dbase[dk * dk_stride] = srow[dk];
                    }
                }
            }
        }
        if (conv_bytes > 0u) {
            std::memcpy(sl_dst + state_floats * sizeof(float),
                        sl_src + state_floats * sizeof(float),
                        conv_bytes);
        }
    }
    return true;
}

/// Convenience in-place host buffer transpose for `.strata-conv` read (`to_transposed=true`)
/// or out-of-place copy helper for `.strata-conv` write (`to_transposed=false`).
inline bool gdn_host_transpose_vec_inplace_agx(std::vector<uint8_t>& buf,
                                               int64_t S, int64_t h_v, int64_t d_conv, int64_t conv_channels,
                                               bool to_transposed) {
    if (buf.empty()) return true;
    std::vector<uint8_t> tmp(buf.size());
    if (!gdn_host_transpose_bytes_agx(tmp.data(), buf.data(), buf.size(),
                                      S, h_v, d_conv, conv_channels, to_transposed)) {
        return false;
    }
    buf.swap(tmp);
    return true;
}

/// `.strata-conv` write adapter: when `STRATA_GDN_STATE_TRANSPOSED=1`, converts checkpoint GDN bytes
/// from transposed `[hv][dv][dk]` back to canonical v1 legacy `[dk][hv][dv]` in `scratch` for disk.
inline const std::vector<uint8_t>& gdn_conv_file_save_view_agx(
    const std::vector<uint8_t>& raw, const std::array<int64_t, 18>& geom,
    std::vector<uint8_t>& scratch) {
    if (!gdn_state_transposed_enabled_agx() || raw.empty()) return raw;
    scratch.resize(raw.size());
    if (!gdn_host_transpose_bytes_agx(scratch.data(), raw.data(), raw.size(),
                                      geom[3], geom[5], geom[6], geom[7], /*to_transposed=*/false)) {
        scratch.clear();
        return raw;
    }
    return scratch;
}

/// `.strata-conv` read adapter: when `STRATA_GDN_STATE_TRANSPOSED=1`, converts loaded legacy v1
/// `[dk][hv][dv]` GDN checkpoint bytes into active transposed `[hv][dv][dk]` layout.
inline bool gdn_conv_file_load_fixup_agx(std::vector<uint8_t>& raw,
                                         const std::array<int64_t, 18>& geom) {
    if (!gdn_state_transposed_enabled_agx() || raw.empty()) return true;
    return gdn_host_transpose_vec_inplace_agx(raw, geom[3], geom[5], geom[6], geom[7], /*to_transposed=*/true);
}

namespace cuda {

#ifdef STRATA_AGX_EXT

bool try_gdn_transposed_multi_agx(float* state, const float* h, int conv_channels,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps, float* y,
                                  int h_k, int h_v, int n_tok, const int32_t* n_keep,
                                  void* stream, int t_out_begin, void* xq_out) noexcept;

bool try_gdn_transposed_groups_agx(const strata::kernels::GdnGroups& groups, const float* h,
                                   int conv_channels, const float* gate, const float* beta,
                                   const float* z, const float* gamma, float eps, float* y,
                                   int h_k, int h_v, bool commit, void* stream,
                                   bool state_only, void* xq_out) noexcept;

bool try_gdn_transposed_commit_layers_agx(float* state, int64_t state_stride, int64_t conv_off,
                                          const float* qkv, int64_t qkv_stride,
                                          const float* h, int64_t h_stride,
                                          const float* gate, const float* beta, int64_t gb_stride,
                                          int conv_channels, int h_k, int h_v, int n_max, int n_layers,
                                          const int32_t* n_keep, void* stream) noexcept;

bool try_gdn_transposed_commit_slots_agx(const strata::kernels::GdnGroups& groups, int64_t stride,
                                         int64_t offset, const float* qkv, const float* hidden,
                                         const float* gate, const float* beta, int channels,
                                         int keys, int heads, int rows, int layers,
                                         void* stream) noexcept;

bool try_gdn_transposed_single_step_agx(float* state, const float* q, const float* k, const float* v,
                                        const float* gate, const float* beta, const float* z,
                                        const float* gamma, float eps, float* y,
                                        int h_k, int h_v, bool silu_gate, void* stream) noexcept;

bool try_gdn_transposed_native_step_agx(float* state, const float* q, const float* k, const float* v,
                                        const float* gate, const float* beta, float* output,
                                        int h_k, int h_v, float scale, void* stream) noexcept;

/// Explicit out-of-place 1-shot GPU transpose (`dst != src`, bank-free 32x33 SMEM tiles).
/// When `n_layers == 1`, `layer_stride_floats` may be 0; when `n_layers > 1`, `layer_stride_floats >= h_v * 16384`.
bool gdn_state_legacy_to_transposed_agx(float* dst, const float* src, int h_v,
                                        int n_layers, int64_t layer_stride_floats,
                                        void* stream) noexcept;

bool gdn_state_transposed_to_legacy_agx(float* dst, const float* src, int h_v,
                                        int n_layers, int64_t layer_stride_floats,
                                        void* stream) noexcept;

/// In-place 1-shot GPU transpose using thread-local per-device 2 MiB scratch (0 B VRAM when feature OFF).
bool gdn_state_transpose_inplace_agx(float* state, int h_v, int n_layers,
                                     int64_t layer_stride_floats, bool to_transposed,
                                     void* stream) noexcept;

/// Read-only legacy-layout view into thread-local per-device 2 MiB scratch (does NOT mutate `state`).
/// Returns nullptr on failure (caller must fail closed).
const float* gdn_state_temp_legacy_view_agx(const float* state, int h_v, void* stream) noexcept;

/// Nesting-safe RAII boundary guard for prefill kernels expecting legacy `[dk][hv][dv]` layout:
/// converts `state` `[hv][dv][dk] -> [dk][hv][dv]` on entry and `[dk][hv][dv] -> [hv][dv][dk]` on exit.
/// Tracks nesting depth per distinct `state*` (zero heap allocation, `noexcept`) and propagates
/// transpose failure via `ok()`. Zero cost (single relaxed atomic check) when `STRATA_GDN_STATE_TRANSPOSED=0`.
class ScopedGdnStateLegacyViewAgx {
public:
    ScopedGdnStateLegacyViewAgx(float* state, int h_v, void* stream) noexcept
        : state_(state), h_v_(h_v), stream_(stream), armed_(false) {
        if (!gdn_state_transposed_enabled_agx() || state_ == nullptr || h_v_ <= 0) return;
        DepthSlot* slot = find_or_alloc_slot(state_);
        if (slot == nullptr) {
            ok_ = false;
            return;
        }
        if (slot->depth == 0) {
            if (!gdn_state_transpose_inplace_agx(state_, h_v_, 1, 0, /*to_transposed=*/false, stream_)) {
                ok_ = false;
                return;
            }
            armed_ = true;
        }
        ++slot->depth;
        slot_ = slot;
        entered_ = true;
    }
    ~ScopedGdnStateLegacyViewAgx() noexcept {
        if (!entered_ || slot_ == nullptr) return;
        if (slot_->depth > 0) --slot_->depth;
        if (slot_->depth == 0) slot_->state = nullptr;
        if (armed_) {
            (void) gdn_state_transpose_inplace_agx(state_, h_v_, 1, 0, /*to_transposed=*/true, stream_);
        }
    }
    bool ok() const noexcept { return ok_; }
    explicit operator bool() const noexcept { return ok_; }
    ScopedGdnStateLegacyViewAgx(const ScopedGdnStateLegacyViewAgx&) = delete;
    ScopedGdnStateLegacyViewAgx& operator=(const ScopedGdnStateLegacyViewAgx&) = delete;

private:
    struct DepthSlot {
        float* state = nullptr;
        int    depth = 0;
    };
    static constexpr size_t kMaxNestedStates = 32u;
    static DepthSlot* find_or_alloc_slot(float* state) noexcept {
        static thread_local DepthSlot s_slots[kMaxNestedStates]{};
        DepthSlot* first_free = nullptr;
        for (size_t i = 0; i < kMaxNestedStates; ++i) {
            if (s_slots[i].state == state && s_slots[i].depth > 0) return &s_slots[i];
            if (first_free == nullptr && s_slots[i].depth == 0) first_free = &s_slots[i];
        }
        if (first_free != nullptr) {
            first_free->state = state;
            first_free->depth = 0;
        }
        return first_free;
    }
    float*     state_ = nullptr;
    int        h_v_ = 0;
    void*      stream_ = nullptr;
    DepthSlot* slot_ = nullptr;
    bool       armed_ = false;
    bool       entered_ = false;
    bool       ok_ = true;
};

#else

inline bool try_gdn_transposed_multi_agx(float*, const float*, int, const float*, const float*,
                                         const float*, const float*, float, float*, int, int, int,
                                         const int32_t*, void*, int, void*) noexcept { return false; }
inline bool try_gdn_transposed_groups_agx(const strata::kernels::GdnGroups&, const float*, int,
                                          const float*, const float*, const float*, const float*,
                                          float, float*, int, int, bool, void*, bool, void*) noexcept { return false; }
inline bool try_gdn_transposed_commit_layers_agx(float*, int64_t, int64_t, const float*, int64_t,
                                                 const float*, int64_t, const float*, const float*,
                                                 int64_t, int, int, int, int, int, const int32_t*,
                                                 void*) noexcept { return false; }
inline bool try_gdn_transposed_commit_slots_agx(const strata::kernels::GdnGroups&, int64_t, int64_t,
                                                const float*, const float*, const float*, const float*,
                                                int, int, int, int, int, void*) noexcept { return false; }
inline bool try_gdn_transposed_single_step_agx(float*, const float*, const float*, const float*,
                                               const float*, const float*, const float*, const float*,
                                               float, float*, int, int, bool, void*) noexcept { return false; }
inline bool try_gdn_transposed_native_step_agx(float*, const float*, const float*, const float*,
                                               const float*, const float*, float*, int, int,
                                               float, void*) noexcept { return false; }
inline bool gdn_state_legacy_to_transposed_agx(float*, const float*, int, int, int64_t, void*) noexcept { return false; }
inline bool gdn_state_transposed_to_legacy_agx(float*, const float*, int, int, int64_t, void*) noexcept { return false; }
inline bool gdn_state_transpose_inplace_agx(float*, int, int, int64_t, bool, void*) noexcept { return false; }
inline const float* gdn_state_temp_legacy_view_agx(const float*, int, void*) noexcept { return nullptr; }

class ScopedGdnStateLegacyViewAgx {
public:
    ScopedGdnStateLegacyViewAgx(float*, int, void*) noexcept {}
    bool ok() const noexcept { return true; }
    explicit operator bool() const noexcept { return true; }
};

#endif  // STRATA_AGX_EXT

}  // namespace cuda
}  // namespace strata::agx
