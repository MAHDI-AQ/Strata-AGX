#pragma once
// include/strata/agx/vision_graph_pipeline.hpp - Fixed-Resolution ViT CUDA Graph Capture,
// Constant-Memory ULDC RoPE Frequency LUT, Zero-Copy Output Control & Double-Buffered
// Vision Pipeline (`STRATA_VIT_CUDA_GRAPH=1`, `STRATA_VISION_ZERO_COPY_OUT=1`,
// `STRATA_VISION_PIPELINE_DEPTH=2`, all opt-in default OFF / depth 1).
//
// Pure C++17/20 host-testable planners and CUDA sidecar API compiled into `strata_vit_own`
// (`vision_graph_pipeline_vit.cu`) when `STRATA_AGX_VISION_GRAPH_PIPELINE=1` and `STRATA_VIT_CUDA`.
// Zero dependencies on `strata_core` so standalone `strata-vision` links cleanly.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::agx {

constexpr int    kVisionGraphLruCapacity     = 4;
constexpr int    kVisionGraphMaxQuarterDim   = 24;  // supports head_dim up to 96 (quarter <= 24)
constexpr int    kVisionPipelineMaxDepth     = 2;

inline bool vision_parse_bool_env(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    std::string s(v);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

inline int vision_parse_int_env(const char* name, int default_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    char* endp = nullptr;
    const long parsed = std::strtol(v, &endp, 10);
    if (endp == v) return default_val;
    return static_cast<int>(parsed);
}

inline bool vision_vit_cuda_graph_enabled() noexcept {
    return vision_parse_bool_env("STRATA_VIT_CUDA_GRAPH");
}

inline bool vision_zero_copy_out_flag_enabled() noexcept {
    return vision_parse_bool_env("STRATA_VISION_ZERO_COPY_OUT");
}

inline int vision_pipeline_depth() noexcept {
    const int raw = vision_parse_int_env("STRATA_VISION_PIPELINE_DEPTH", 1);
    return std::clamp(raw, 1, kVisionPipelineMaxDepth);
}

inline int vision_fp8_tc_mode_env_local() noexcept {
    const int m = vision_parse_int_env("STRATA_VIT_FP8_TC", 0);
    return (m >= 1 && m <= 3) ? m : 0;
}

inline bool vision_low_prio_stream_enabled() noexcept {
    return vision_parse_bool_env("STRATA_VISION_LOW_PRIO_STREAM");
}

inline bool vision_prewarm_fhd_enabled() noexcept {
    return vision_parse_bool_env("STRATA_VISION_PREWARM_FHD");
}

inline int vision_fp8_protect_ends_env_local() noexcept {
    const int lvl = vision_parse_int_env("STRATA_VIT_FP8_PROTECT_ENDS", 0);
    return std::clamp(lvl, 0, 3);
}

inline bool vision_graph_pipeline_should_run(bool skip_host_d2h) noexcept {
    if (!vision_vit_cuda_graph_enabled() && !skip_host_d2h && vision_pipeline_depth() < 2) {
        return false;
    }
    // Fail closed for legacy FP8 modes 1/2 so VitGpu never silently drops FP8 to FP16 cublasGemmEx.
    // Mode 0 (FP16) and Mode 3 (K_GRP=128 FP8 QMMA) both execute natively inside the graph pipeline.
    const int fp8_m = vision_fp8_tc_mode_env_local();
    if (fp8_m == 1 || fp8_m == 2) {
        return false;
    }
    return true;
}

/// Host-side exact precomputation of the ViT 2D RoPE frequency LUT (`powf(theta_scale, k)` for
/// `k = 0 .. head_dim/4 - 1`). Uploaded once into `__constant__` memory outside graph capture to
/// replace per-thread `powf()` calls with 1-cycle uniform `LDC`/`ULDC` broadcasts.
inline bool vision_build_rope_freq_table(float theta_scale, int head_dim,
                                         float out_freq[kVisionGraphMaxQuarterDim],
                                         int& out_quarter) noexcept {
    out_quarter = 0;
    if (out_freq == nullptr || head_dim <= 0 || (head_dim % 4) != 0) return false;
    const int quarter = head_dim / 4;
    if (quarter <= 0 || quarter > kVisionGraphMaxQuarterDim) return false;
    for (int k = 0; k < kVisionGraphMaxQuarterDim; ++k) {
        out_freq[k] = (k < quarter) ? std::pow(theta_scale, static_cast<float>(k)) : 0.0f;
    }
    out_quarter = quarter;
    return true;
}

/// Full work-buffer signature tracked on `VisionGraphPipelineCtx`: any buffer growth / reallocation
/// in `VitGpuImpl::size_buffers()` changes this signature and forces full graph-cache invalidation
/// (zero stale device pointer replay / zero Xid 31 UAF).
struct VisionGraphWorkBufSig {
    int       cap_patches = 0;
    size_t    sp_elems    = 0;
    uintptr_t d_x         = 0;
    uintptr_t d_ctx       = 0;
    uintptr_t d_y         = 0;
    uintptr_t d_out       = 0;
    uintptr_t d_a         = 0;
    uintptr_t d_f16       = 0;
    uintptr_t d_q16       = 0;
    uintptr_t d_k16       = 0;
    uintptr_t d_v16       = 0;
    uintptr_t d_S         = 0;

    bool operator==(const VisionGraphWorkBufSig& o) const noexcept {
        return cap_patches == o.cap_patches && sp_elems == o.sp_elems &&
               d_x == o.d_x && d_ctx == o.d_ctx && d_y == o.d_y && d_out == o.d_out &&
               d_a == o.d_a && d_f16 == o.d_f16 && d_q16 == o.d_q16 &&
               d_k16 == o.d_k16 && d_v16 == o.d_v16 && d_S == o.d_S;
    }
    bool operator!=(const VisionGraphWorkBufSig& o) const noexcept { return !(*this == o); }
};

/// Canonical cache key for fixed-resolution ViT CUDA Graph capture.
/// Includes `d_patch_in`, `d_x`, and `d_out` addresses so work-buffer reallocation on a larger
/// image can never replay stale device pointers.
struct VisionGraphKey {
    int       pw             = 0;
    int       ph             = 0;
    int       n_patches      = 0;
    int       k_rows         = 0;
    int       fp8_mode       = 0;
    int       protect_ends   = 0;
    int       fa2_active     = 0;
    int       fp8_fa2_active = 0;
    int       int8_tc_active = 0;
    int       direct_out16   = 0;
    int       patch_in_f16   = 0;
    int       round_out      = 0;
    uintptr_t d_patch_in     = 0;
    uintptr_t d_x            = 0;
    uintptr_t d_out          = 0;

    bool operator==(const VisionGraphKey& o) const noexcept {
        return pw == o.pw && ph == o.ph && n_patches == o.n_patches &&
               k_rows == o.k_rows && fp8_mode == o.fp8_mode &&
               protect_ends == o.protect_ends &&
               fa2_active == o.fa2_active && fp8_fa2_active == o.fp8_fa2_active &&
               int8_tc_active == o.int8_tc_active && direct_out16 == o.direct_out16 &&
               patch_in_f16 == o.patch_in_f16 && round_out == o.round_out &&
               d_patch_in == o.d_patch_in && d_x == o.d_x && d_out == o.d_out;
    }
};

enum class VisionGraphSlotAction : int {
    kWarmupDirect   = 0,  // First sighting of key: run stream-direct to warm BLAS/FA2 workspaces
    kCaptureAndRun  = 1,  // Second sighting: capture graph on vit_stream, instantiate, launch
    kReplayCached   = 2,  // Cached executable graph ready: 1-call cudaGraphLaunch
    kFallbackDirect = 3,  // Key previously failed capture: run stream-direct without retrying
};

/// Pure host-testable 4-slot LRU tracker controlling warm-then-capture graph lifecycle.
template <int Cap = kVisionGraphLruCapacity>
struct VisionGraphLruTracker {
    struct Entry {
        bool           occupied       = false;
        bool           warmed         = false;
        bool           has_exec       = false;
        bool           capture_failed = false;
        uint64_t       lru_tick       = 0;
        VisionGraphKey key{};
    };

    std::array<Entry, static_cast<size_t>(Cap)> entries{};
    uint64_t tick       = 0;
    uint64_t hits       = 0;
    uint64_t misses     = 0;
    uint64_t evictions  = 0;
    uint64_t captures   = 0;
    uint64_t fallbacks  = 0;

    /// Lookup or allocate an LRU slot for `key`. Sets `out_evicted_idx` to the slot index that
    /// held a previous executable graph if eviction occurred (so the CUDA owner destroys it first).
    int lookup_or_allocate(const VisionGraphKey& key,
                           bool graph_capture_allowed,
                           VisionGraphSlotAction& out_action,
                           bool& out_evicted) noexcept {
        out_evicted = false;
        for (int i = 0; i < Cap; ++i) {
            Entry& e = entries[static_cast<size_t>(i)];
            if (e.occupied && e.key == key) {
                e.lru_tick = ++tick;
                if (!graph_capture_allowed || e.capture_failed) {
                    out_action = VisionGraphSlotAction::kFallbackDirect;
                    return i;
                }
                if (e.has_exec) {
                    ++hits;
                    out_action = VisionGraphSlotAction::kReplayCached;
                    return i;
                }
                if (e.warmed) {
                    out_action = VisionGraphSlotAction::kCaptureAndRun;
                    return i;
                }
                out_action = VisionGraphSlotAction::kWarmupDirect;
                return i;
            }
        }

        ++misses;
        int victim = 0;
        for (int i = 0; i < Cap; ++i) {
            if (!entries[static_cast<size_t>(i)].occupied) {
                victim = i;
                break;
            }
            if (entries[static_cast<size_t>(i)].lru_tick < entries[static_cast<size_t>(victim)].lru_tick) {
                victim = i;
            }
        }

        Entry& slot = entries[static_cast<size_t>(victim)];
        if (slot.occupied) {
            out_evicted = true;
            ++evictions;
        }
        slot = Entry{};
        slot.occupied = true;
        slot.lru_tick = ++tick;
        slot.key      = key;
        out_action    = graph_capture_allowed ? VisionGraphSlotAction::kWarmupDirect
                                              : VisionGraphSlotAction::kFallbackDirect;
        return victim;
    }

    void mark_warmed(int idx) noexcept {
        if (idx >= 0 && idx < Cap) entries[static_cast<size_t>(idx)].warmed = true;
    }
    void mark_captured(int idx) noexcept {
        if (idx >= 0 && idx < Cap) {
            entries[static_cast<size_t>(idx)].has_exec = true;
            entries[static_cast<size_t>(idx)].capture_failed = false;
            ++captures;
        }
    }
    void mark_capture_failed(int idx) noexcept {
        if (idx >= 0 && idx < Cap) {
            entries[static_cast<size_t>(idx)].has_exec = false;
            entries[static_cast<size_t>(idx)].capture_failed = true;
            ++fallbacks;
        }
    }
    void invalidate_all() noexcept {
        for (auto& e : entries) e = Entry{};
    }
};

/// Pure host-testable double-buffer slot selector for `STRATA_VISION_PIPELINE_DEPTH=2`.
struct VisionDoubleBufPlan {
    int  depth       = 1;
    int  slot_idx    = 0;
    bool use_alt_ctx = false;
};

inline VisionDoubleBufPlan vision_pipeline_select_slot(int depth, uint64_t frame_seq) noexcept {
    VisionDoubleBufPlan p{};
    p.depth       = std::clamp(depth, 1, kVisionPipelineMaxDepth);
    p.slot_idx    = (p.depth >= 2) ? static_cast<int>(frame_seq & 1ull) : 0;
    p.use_alt_ctx = (p.slot_idx == 1);
    return p;
}

struct VisionGraphPipelineStats {
    uint64_t graph_hits       = 0;
    uint64_t graph_misses     = 0;
    uint64_t graph_captures   = 0;
    uint64_t graph_evictions  = 0;
    uint64_t graph_fallbacks  = 0;
    uint64_t direct_encodes   = 0;
    uint64_t zero_copy_skips  = 0;
    uint64_t pinned_d2h_runs  = 0;
    uint64_t rope_lut_uploads = 0;
};

/// Lightweight POD descriptor of a loaded ViT GPU tower passed to `vision_graph_pipeline_vit.cu`.
struct VisionGraphMatDesc {
    const void* ptr   = nullptr;
    int         kind  = 0;  // matches strata_vit::Kind (0=F32, 1=F16, 2=BF16, 3=BH, 4=HF)
    int         rows  = 0;
    int         cols  = 0;
    bool        is_q8 = false;
};

struct VisionGraphLayerDesc {
    const float*       ln1_w  = nullptr;
    const float*       ln1_b  = nullptr;
    const float*       ln2_w  = nullptr;
    const float*       ln2_b  = nullptr;
    const float*       qkv_b  = nullptr;
    const float*       o_b    = nullptr;
    const float*       up_b   = nullptr;
    const float*       down_b = nullptr;
    VisionGraphMatDesc qkv{};
    VisionGraphMatDesc o{};
    VisionGraphMatDesc up{};
    VisionGraphMatDesc down{};
};

using VisionGraphFp8GemmFn = bool (*)(
    int device, const void* w_ptr, const void* a_ptr, bool is_bf16,
    int m, int n, int k, float* y_out, std::string& err, void* stream) noexcept;

struct VisionGraphTowerDesc {
    int    device        = 0;
    void*  cublas_handle = nullptr;
    int    patch         = 16;
    int    width         = 0;
    int    heads         = 0;
    int    head_dim      = 0;
    int    ffn           = 0;
    int    pos_grid      = 0;
    int    merger_hidden = 0;
    int    out_dim       = 0;
    float  eps           = 1e-6f;
    float  rope_theta    = 10000.0f;
    int    cap_patches   = 0;
    int    k_rows        = 512;
    size_t sp_elems      = 0;
    int    n_pad         = 0;
    int    q_align       = 0;
    bool   round_out     = false;
    int    fp8_mode      = 0;
    VisionGraphFp8GemmFn fp8_gemm = nullptr;

    const float*       patch_w     = nullptr;
    const uint16_t*    patch_w_f16 = nullptr;
    bool               patch_in_f16 = false;
    const float*       patch_b     = nullptr;
    const float*       pos     = nullptr;
    const float*       post_w  = nullptr;
    const float*       post_b  = nullptr;
    const float*       mm0_b   = nullptr;
    const float*       mm2_b   = nullptr;
    VisionGraphMatDesc mm0{};
    VisionGraphMatDesc mm2{};

    float*    d_x      = nullptr;
    float*    d_ctx    = nullptr;
    float*    d_y      = nullptr;
    float*    d_out    = nullptr;
    uint16_t* d_a      = nullptr;
    uint16_t* d_f16    = nullptr;
    uint16_t* d_q16    = nullptr;
    uint16_t* d_k16    = nullptr;
    uint16_t* d_v16    = nullptr;
    uint16_t* d_S      = nullptr;
    uint16_t* d_q8_f16 = nullptr;

    const VisionGraphLayerDesc* layers   = nullptr;
    int                         n_layers = 0;
};

struct VisionGraphPipelineCtx;

#if defined(STRATA_AGX_VISION_GRAPH_PIPELINE) && defined(STRATA_VIT_CUDA)

VisionGraphPipelineCtx* vision_graph_pipeline_create(int device) noexcept;
void vision_graph_pipeline_destroy(VisionGraphPipelineCtx* ctx) noexcept;
void* vision_graph_pipeline_vit_stream(VisionGraphPipelineCtx* ctx) noexcept;
float* vision_graph_pipeline_acquire_alt_ctx(VisionGraphPipelineCtx* ctx, size_t elems, std::string& err) noexcept;

/// Execute full ViT forward pass on dedicated `vit_stream` using `__constant__` ULDC RoPE freq LUT
/// and optional LRU=4 CUDA Graph capture/replay. When `skip_host_d2h` is true, keeps output in
/// `tower.d_out` (zero pageable host D2H) and synchronizes `vit_stream` so `cuda_last_output()` is
/// immediately visible to CUDA-IPC / pinned-SHM writers.
bool vision_graph_pipeline_encode(
    VisionGraphPipelineCtx* ctx,
    const VisionGraphTowerDesc& tower,
    const float* d_patch_in,
    int pw,
    int ph,
    int nbx,
    bool skip_host_d2h,
    std::vector<float>& rows_out,
    int& nx,
    int& ny,
    std::string& err) noexcept;

VisionGraphPipelineStats vision_graph_pipeline_stats(const VisionGraphPipelineCtx* ctx) noexcept;

/// Thin VitGpuImpl adapter keeping `terminal/tools/vision/own/vit_gpu.cu` hook <= 4 lines.
template <typename ImplT>
inline bool vision_graph_try_encode_impl(
    ImplT& m, const float* d_patch_in, int pw, int ph, int nbx,
    std::vector<float>& rows, int& nx, int& ny, std::string& err,
    bool patch_in_f16 = false) {
    if (m.vision_graph_ctx == nullptr) {
        m.vision_graph_ctx = vision_graph_pipeline_create(m.device);
        if (m.vision_graph_ctx == nullptr) {
            err = "vision_graph_pipeline: failed to create CUDA stream context";
            return false;
        }
    }
    auto pack_mat = [](const auto& w) noexcept -> VisionGraphMatDesc {
        VisionGraphMatDesc d{};
        d.ptr   = w.p;
        d.kind  = static_cast<int>(w.kind);
        d.rows  = w.rows;
        d.cols  = w.cols;
        d.is_q8 = w.is_q8;
        return d;
    };
    std::vector<VisionGraphLayerDesc> ldescs(m.layers.size());
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const auto& src = m.layers[i];
        VisionGraphLayerDesc& dst = ldescs[i];
        dst.ln1_w  = src.ln1_w;
        dst.ln1_b  = src.ln1_b;
        dst.ln2_w  = src.ln2_w;
        dst.ln2_b  = src.ln2_b;
        dst.qkv_b  = src.qkv_b;
        dst.o_b    = src.o_b;
        dst.up_b   = src.up_b;
        dst.down_b = src.down_b;
        dst.qkv    = pack_mat(src.qkv);
        dst.o      = pack_mat(src.o);
        dst.up     = pack_mat(src.up);
        dst.down   = pack_mat(src.down);
    }

    VisionGraphTowerDesc td{};
    td.device        = m.device;
    td.cublas_handle = static_cast<void*>(m.blas);
    td.patch         = m.g.patch;
    td.width         = m.g.width;
    td.heads         = m.g.heads;
    td.head_dim      = m.g.head_dim;
    td.ffn           = m.g.ffn;
    td.pos_grid      = m.g.pos_grid;
    td.merger_hidden = m.g.merger_hidden;
    td.out_dim       = m.g.out_dim;
    td.eps           = m.g.eps;
    td.rope_theta    = m.g.rope_theta;
    td.cap_patches   = m.cap_patches;
    td.k_rows        = m.kRows;
    td.sp_elems      = m.sp_elems;
    td.n_pad         = m.n_pad;
    td.q_align       = m.q_align;
    td.round_out     = m.round_out;
    td.patch_w       = m.patch_w;
    td.patch_w_f16   = m.patch_w_f16;
    td.patch_in_f16  = patch_in_f16;
    td.patch_b       = m.patch_b;
    td.pos           = m.pos;
    td.post_w        = m.post_w;
    td.post_b        = m.post_b;
    td.mm0_b         = m.mm0_b;
    td.mm2_b         = m.mm2_b;
    td.mm0           = pack_mat(m.mm0);
    td.mm2           = pack_mat(m.mm2);
    td.d_x           = m.d_x;
    td.d_ctx         = m.d_ctx;
    td.d_y           = m.d_y;
    td.d_out         = m.d_out;
    td.d_a           = m.d_a;
    td.d_f16         = m.d_f16;
    td.d_q16         = m.d_q16;
    td.d_k16         = m.d_k16;
    td.d_v16         = m.d_v16;
    td.d_S           = m.d_S;
    td.d_q8_f16      = m.d_q8_f16;
    td.layers        = ldescs.data();
    td.n_layers      = static_cast<int>(ldescs.size());

    return vision_graph_pipeline_encode(
        m.vision_graph_ctx, td, d_patch_in, pw, ph, nbx, m.vision_skip_host_d2h,
        rows, nx, ny, err);
}

struct VisionZeroCopySkipScope {
    void* gpu_obj = nullptr;
    void (*restore_fn)(void*) noexcept = nullptr;
    ~VisionZeroCopySkipScope() noexcept {
        if (gpu_obj != nullptr && restore_fn != nullptr) restore_fn(gpu_obj);
    }
    VisionZeroCopySkipScope(const VisionZeroCopySkipScope&) = delete;
    VisionZeroCopySkipScope& operator=(const VisionZeroCopySkipScope&) = delete;
    VisionZeroCopySkipScope() = default;
};

#endif  // STRATA_AGX_VISION_GRAPH_PIPELINE && STRATA_VIT_CUDA

}  // namespace strata::agx

#if defined(STRATA_AGX_VISION_GRAPH_PIPELINE) && defined(STRATA_VIT_CUDA)
#define STRATA_AGX_VISION_ZERO_COPY_SCOPE(gpu_uptr, out_str, def_shm_str) \
    strata::agx::VisionZeroCopySkipScope _agx_zc_scope{}; \
    if ((gpu_uptr) && strata::agx::vision_shm_can_skip_host_d2h((out_str), (def_shm_str))) { \
        (gpu_uptr)->set_skip_host_d2h(true); \
        _agx_zc_scope.gpu_obj = (gpu_uptr).get(); \
        _agx_zc_scope.restore_fn = [](void* _p) noexcept { static_cast<strata_vit::VitGpu*>(_p)->set_skip_host_d2h(false); }; \
    }
#define STRATA_AGX_VISION_PREWARM_FHD(gpu_uptr, geo_ref, opts_ref, encode_fn, clock_type) \
    do { \
        if ((gpu_uptr) && strata::agx::vision_prewarm_fhd_enabled() && \
            ((opts_ref).max_tokens == 0 || (opts_ref).max_tokens >= 2040)) { \
            const auto _fw0 = clock_type::now(); \
            ImageU8 _fhd_gray; \
            _fhd_gray.w = 1920; _fhd_gray.h = 1088; \
            _fhd_gray.rgb.assign((size_t) 1920 * 1088 * 3, 128); \
            PreparedImage _fhd_wp; \
            std::vector<float> _fhd_rows; \
            int _fhd_nx = 0, _fhd_ny = 0; \
            std::string _fhd_err; \
            const int _fhd_passes = strata::agx::vision_vit_cuda_graph_enabled() ? 2 : 1; \
            bool _fhd_ok = prepare_image(_fhd_gray, (geo_ref), (opts_ref).min_tokens, (opts_ref).max_tokens, _fhd_wp, _fhd_err); \
            for (int _p = 0; _fhd_ok && _p < _fhd_passes; ++_p) \
                _fhd_ok = (encode_fn)(_fhd_wp, _fhd_rows, _fhd_nx, _fhd_ny, _fhd_err); \
            if (_fhd_ok) \
                std::fprintf(stderr, "strata-vision: pre-warmed FHD 1920x1088 (%d tokens, %d pass%s) in %.1f ms\n", \
                             _fhd_nx * _fhd_ny, _fhd_passes, _fhd_passes == 1 ? "" : "es", \
                             std::chrono::duration<double, std::milli>(clock_type::now() - _fw0).count()); \
        } \
    } while (0)
#else
#define STRATA_AGX_VISION_ZERO_COPY_SCOPE(gpu_uptr, out_str, def_shm_str) ((void) 0)
#define STRATA_AGX_VISION_PREWARM_FHD(gpu_uptr, geo_ref, opts_ref, encode_fn, clock_type) ((void) 0)
#endif
