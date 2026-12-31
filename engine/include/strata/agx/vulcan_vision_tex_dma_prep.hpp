#pragma once
// include/strata/agx/vulcan_vision_tex_dma_prep.hpp - Opt-in NVDEC/nvJPEG + fixed-function TEX
// (`cudaTextureObject_t`, `cudaReadModeNormalizedFloat`, `cudaFilterModePoint`, `cudaAddressModeBorder`)
// zero-SM 1440p ViT patch pre-processor (`STRATA_VISION_TEX_HW=1|2`, default OFF).
//
// Design guarantees:
//   - Strict default=0: unset environment leaves upstream CPU image_prep + vit_gpu unchanged.
//   - Zero hard link/header dependency on libnvjpeg: dynamically probed at runtime via dlopen
//     (`libnvjpeg.so.<CUDART_MAJOR>` first, then `libnvjpeg.so` fallback), cascading
//     `NVJPEG_BACKEND_HARDWARE (3) -> NVJPEG_BACKEND_GPU_HYBRID (2) -> NVJPEG_BACKEND_HYBRID (1)`
//     with fail-closed fallback to stb_image for progressive/CMYK/410/411 JPEGs or absent library.
//   - Lossless 1440p `.png` & 1:1 zero-downscale fidelity: strictly uses `cudaFilterModePoint`
//     (zero bilinear/bicubic blur on 1-pixel micro-text HUD OCR), hardware `cudaAddressModeBorder`
//     black border padding matching `vision_zero_downscale.hpp` byte-for-byte, and exact
//     `<= 1e-6` normalization parity (`FP32`, `FP16`, `BF16` outputs).
//   - CUDA Graph capture safe: fails closed cleanly if `cudaStreamIsCapturing` is active.
//   - Pure C++17 header: safe to include from CPU-only, HIP, Metal, and SYCL translation units.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace strata::agx {

enum class VulcanTexOutDtype : int32_t {
    kFp32 = 0,
    kFp16 = 1,
    kBf16 = 2,
};

enum class VulcanJpegBackend : int32_t {
    kNone = 0,
    kNvjpegHardware = 1,
    kNvjpegGpuHybrid = 2,
    kNvjpegHybrid = 3,
    kStbiFallback = 4,
};

struct VulcanTexPatchPlan {
    int sw = 0;
    int sh = 0;
    int tw = 0;
    int th = 0;
    int left = 0;
    int top = 0;
    int resized_w = 0;
    int resized_h = 0;
    int patch = 16;
    int merge = 2;
    int pw = 0;
    int ph = 0;
    int nbx = 0;
    int n_patches = 0;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float stdv[3] = {0.5f, 0.5f, 0.5f};
    VulcanTexOutDtype out_dtype = VulcanTexOutDtype::kFp32;
    bool use_linear_filter = false;
    bool valid = false;
};

struct VulcanVisionTexStats {
    uint64_t frames_prepared = 0;
    uint64_t tex_cache_hits = 0;
    uint64_t tex_cache_misses = 0;
    uint64_t jpeg_nvjpeg_hits = 0;
    uint64_t jpeg_stbi_fallbacks = 0;
    uint64_t capture_rejections = 0;
    uint64_t pinned_d2h_copies = 0;
    VulcanJpegBackend active_jpeg_backend = VulcanJpegBackend::kNone;
    int nvjpeg_hw_init_status = -1;
    int nvjpeg_active_init_status = -1;
    int async_engine_count = 0;
    bool nvjpeg_dlopen_loaded = false;
};

/// Parse `STRATA_VISION_TEX_HW`:
///   0 (default) = disabled
///   1 / true / on / yes = point-sampled TEX hardware patch prep + optional nvJPEG
///   2 = point-sampled on 1:1 / zero-downscale, optional linear TEX resample when resizing
inline int vulcan_vision_tex_hw_mode() noexcept {
    const char* raw = std::getenv("STRATA_VISION_TEX_HW");
    if (raw == nullptr || raw[0] == '\0') return 0;
    std::string s(raw);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return 0;
    const size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "0" || s == "false" || s == "off" || s == "no") return 0;
    if (s == "2" || s == "linear") return 2;
    if (s == "1" || s == "true" || s == "on" || s == "yes" || s == "point") return 1;
    return 0;
}

inline bool vulcan_vision_tex_hw_enabled() noexcept {
    return vulcan_vision_tex_hw_mode() >= 1;
}

inline bool vulcan_tex_is_jpeg_magic(const uint8_t* data, size_t n) noexcept {
    return data != nullptr && n >= 3u && data[0] == 0xFFu && data[1] == 0xD8u && data[2] == 0xFFu;
}

inline bool vulcan_tex_is_png_magic(const uint8_t* data, size_t n) noexcept {
    static constexpr uint8_t kPngSig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    return data != nullptr && n >= 8u && std::memcmp(data, kPngSig, 8u) == 0;
}

/// Pure JPEG SOF marker scanner: returns true ONLY for baseline sequential DCT (SOF0 0xFFC0)
/// with 8-bit sample precision and 1 or 3 components (fails closed on progressive SOF2, lossless
/// SOF3, arithmetic coding, or malformed streams so callers fall back cleanly to stb_image).
/// Optionally writes image `(width, height)` to `out_w`/`out_h` when non-null.
inline bool vulcan_tex_jpeg_parse_baseline_sof(const uint8_t* data, size_t n,
                                               int* out_w = nullptr, int* out_h = nullptr) noexcept {
    if (!vulcan_tex_is_jpeg_magic(data, n)) return false;
    size_t pos = 2u;
    while (pos + 4u <= n) {
        if (data[pos] != 0xFFu) return false;
        while (pos < n && data[pos] == 0xFFu) ++pos;
        if (pos >= n) return false;
        const uint8_t marker = data[pos++];
        if (marker == 0xD8u || marker == 0x01u || (marker >= 0xD0u && marker <= 0xD7u)) continue;
        if (marker == 0xD9u || marker == 0xDAu) return false;  // EOI or SOS before SOF
        if (pos + 2u > n) return false;
        const size_t seg_len = (static_cast<size_t>(data[pos]) << 8) | static_cast<size_t>(data[pos + 1]);
        if (seg_len < 2u || pos + seg_len > n) return false;
        if (marker == 0xC0u) {
            // SOF0: [len_hi, len_lo, precision(1), height(2), width(2), ncomp(1), ...]
            if (seg_len < 8u) return false;
            const uint8_t precision = data[pos + 2u];
            const int h = (static_cast<int>(data[pos + 3u]) << 8) | static_cast<int>(data[pos + 4u]);
            const int w = (static_cast<int>(data[pos + 5u]) << 8) | static_cast<int>(data[pos + 6u]);
            const uint8_t ncomp = data[pos + 7u];
            if (precision == 8u && (ncomp == 1u || ncomp == 3u) && w > 0 && h > 0) {
                if (out_w != nullptr) *out_w = w;
                if (out_h != nullptr) *out_h = h;
                return true;
            }
            return false;
        }
        // Any other SOF marker (0xC1..0xCF except DHT 0xC4, JPG 0xC8, DAC 0xCC) -> fail closed.
        if (marker >= 0xC1u && marker <= 0xCFu && marker != 0xC4u && marker != 0xC8u && marker != 0xCCu) {
            return false;
        }
        pos += seg_len;
    }
    return false;
}

inline bool vulcan_tex_jpeg_is_baseline_sof(const uint8_t* data, size_t n) noexcept {
    return vulcan_tex_jpeg_parse_baseline_sof(data, n, nullptr, nullptr);
}

/// Check nvjpegChromaSubsampling_t eligibility (444=0, 422=1, 420=2, 440=3, GRAY=6).
/// Rejects 411 (4), 410 (5), 410V (7), UNKNOWN (-1), and unsupported component counts.
inline bool vulcan_tex_jpeg_subsampling_eligible(int n_components, int subsampling) noexcept {
    if (n_components != 1 && n_components != 3) return false;
    return subsampling == 0 || subsampling == 1 || subsampling == 2 || subsampling == 3 || subsampling == 6;
}

/// Pure C++17 planner for 2D TEX patch gather matching `vision_zero_downscale.hpp` + `vit_gpu.cu`.
/// Guarantees `use_linear_filter == false` (strict `cudaFilterModePoint`) whenever `zero_downscale`
/// is true or dimensions match 1:1 (zero 1-pixel HUD blur).
inline VulcanTexPatchPlan vulcan_tex_compute_plan(
    int sw, int sh, int tw, int th, int patch, int merge,
    const float mean[3], const float stdv[3],
    VulcanTexOutDtype out_dtype, bool zero_downscale, bool request_linear) noexcept {
    VulcanTexPatchPlan p{};
    if (sw <= 0 || sh <= 0 || tw <= 0 || th <= 0 || patch <= 0 || merge <= 0) return p;
    const int align = patch * merge;
    if (align <= 0 || (tw % align) != 0 || (th % align) != 0) return p;
    if (mean == nullptr || stdv == nullptr) return p;
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(mean[c]) || !std::isfinite(stdv[c]) || std::fabs(stdv[c]) < 1e-12f) return p;
        p.mean[c] = mean[c];
        p.stdv[c] = stdv[c];
    }

    p.sw = sw;
    p.sh = sh;
    p.tw = tw;
    p.th = th;
    p.patch = patch;
    p.merge = merge;
    p.pw = tw / patch;
    p.ph = th / patch;
    p.nbx = p.pw / merge;
    p.n_patches = p.pw * p.ph;
    p.out_dtype = out_dtype;

    if (zero_downscale) {
        if (tw < sw || th < sh) return VulcanTexPatchPlan{};
        p.resized_w = sw;
        p.resized_h = sh;
        p.left = (tw - sw) / 2;
        p.top = (th - sh) / 2;
        p.use_linear_filter = false;  // MANDATORY point mode on zero-downscale.
    } else if (tw == sw && th == sh) {
        p.resized_w = sw;
        p.resized_h = sh;
        p.left = 0;
        p.top = 0;
        p.use_linear_filter = false;  // MANDATORY point mode on 1:1 exact resolution.
    } else if (request_linear) {
        // Aspect-preserving ceil fit matching image_resize.cpp resize_pad_ceil geometry.
        const double sx = static_cast<double>(tw) / static_cast<double>(sw);
        const double sy = static_cast<double>(th) / static_cast<double>(sh);
        const double s = (sx < sy) ? sx : sy;
        p.resized_w = std::min(tw, std::max(1, static_cast<int>(std::ceil(static_cast<double>(sw) * s))));
        p.resized_h = std::min(th, std::max(1, static_cast<int>(std::ceil(static_cast<double>(sh) * s))));
        p.left = (tw - p.resized_w) / 2;
        p.top = (th - p.resized_h) / 2;
        p.use_linear_filter = true;
    } else {
        // Exact point-sampled pad mode (caller supplies already-resized or smaller exact image).
        if (tw < sw || th < sh) return VulcanTexPatchPlan{};
        p.resized_w = sw;
        p.resized_h = sh;
        p.left = (tw - sw) / 2;
        p.top = (th - sh) / 2;
        p.use_linear_filter = false;
    }

    p.valid = (p.pw > 0 && p.ph > 0 && p.nbx > 0 && p.n_patches > 0 && p.merge == 2);
    return p;
}

inline size_t vulcan_tex_out_elem_bytes(VulcanTexOutDtype dt) noexcept {
    return (dt == VulcanTexOutDtype::kFp32) ? sizeof(float) : sizeof(uint16_t);
}

inline size_t vulcan_tex_out_total_bytes(const VulcanTexPatchPlan& p) noexcept {
    if (!p.valid) return 0u;
    const size_t k0 = 3u * static_cast<size_t>(p.patch) * static_cast<size_t>(p.patch);
    return static_cast<size_t>(p.n_patches) * k0 * vulcan_tex_out_elem_bytes(p.out_dtype);
}

inline const char* vulcan_jpeg_backend_name(VulcanJpegBackend b) noexcept {
    switch (b) {
        case VulcanJpegBackend::kNvjpegHardware:  return "NVJPEG_BACKEND_HARDWARE";
        case VulcanJpegBackend::kNvjpegGpuHybrid: return "NVJPEG_BACKEND_GPU_HYBRID";
        case VulcanJpegBackend::kNvjpegHybrid:    return "NVJPEG_BACKEND_HYBRID";
        case VulcanJpegBackend::kStbiFallback:    return "stb_image";
        default:                                  return "none";
    }
}

// =================================================================================================
// CUDA Fixed-Function TEX + Optional dlopen nvJPEG Runtime API (built in vulcan_vision_tex_dma_vit.cu)
// =================================================================================================

struct VulcanVisionTexCtx;

#if defined(STRATA_VIT_CUDA) || defined(STRATA_AGX_VULCAN_VISION_TEX) || defined(STRATA_AGX_EXT)

VulcanVisionTexCtx* vulcan_vision_tex_ctx_create(int device) noexcept;
void vulcan_vision_tex_ctx_destroy(VulcanVisionTexCtx* ctx) noexcept;
VulcanVisionTexStats vulcan_vision_tex_ctx_stats(const VulcanVisionTexCtx* ctx) noexcept;
void* vulcan_vision_tex_ctx_stream(VulcanVisionTexCtx* ctx) noexcept;

/// Prepare 2x2-merge-ordered ViT patches [N][3][P][P] directly on GPU from host RGB8 using
/// pinned uchar4 staging -> DMA cudaMemcpy2DToArrayAsync -> hardware TEX.B.P (`tex2D<float4>`).
bool vulcan_vision_tex_prepare_rgb8(
    VulcanVisionTexCtx* ctx, const uint8_t* src_rgb, const VulcanTexPatchPlan& plan,
    void* d_out, void* stream, std::string& err) noexcept;

/// Same as above when source pixels are already 4-channel RGBA8 (`uchar4`).
bool vulcan_vision_tex_prepare_rgba8(
    VulcanVisionTexCtx* ctx, const uint8_t* src_rgba, const VulcanTexPatchPlan& plan,
    void* d_out, void* stream, std::string& err) noexcept;

/// Callback invoked once JPEG dimensions are known so the caller (e.g. VitGpu) can size `d_out`.
using VulcanTexEnsureOutFn = bool (*)(void* user, int tw, int th, int n_patches, void** d_out_ptr, std::string& err);

/// Attempt GPU-resident JPEG decode via dlopen'd libnvjpeg (`HARDWARE -> GPU_HYBRID -> HYBRID`)
/// directly into VRAM -> GPU RGB24->uchar4 -> cudaMemcpy2DToArrayAsync(D2D) -> hardware TEX.B.P
/// patch gather. Returns false (leaving `err` empty on benign unsupported fallback, non-empty on
/// hard CUDA error) so the caller can seamlessly fall back to stb_image.
bool vulcan_vision_tex_try_decode_jpeg_to_patches(
    VulcanVisionTexCtx* ctx, const uint8_t* jpeg_bytes, size_t jpeg_len,
    int patch, int merge, const float mean[3], const float stdv[3],
    bool zero_downscale, int target_w, int target_h, bool allow_linear_resize,
    VulcanTexOutDtype out_dtype, VulcanTexEnsureOutFn ensure_out_cb, void* cb_user,
    VulcanTexPatchPlan& out_plan, VulcanJpegBackend& out_backend,
    void* stream, std::string& err) noexcept;

/// Reusable pinned-host D2H helper replacing synchronous pageable `cudaMemcpy(..., D2H)` on stream 0.
bool vulcan_vision_tex_copy_out_pinned_d2h(
    VulcanVisionTexCtx* ctx, float* dst_host, const float* d_src, size_t n_floats,
    void* stream, std::string& err) noexcept;

/// Record completion on `ctx`'s `vis_stream` and order `consumer_stream` (e.g. legacy stream 0
/// before cuBLAS `patch_embed`) after it via GPU event wait — zero host stall, zero stream-0 race.
bool vulcan_vision_tex_fence_to_stream(
    VulcanVisionTexCtx* ctx, void* consumer_stream, std::string& err) noexcept;

/// Order `ctx`'s `vis_stream` after `producer_stream` (e.g. legacy stream 0 after ViT projector
/// writes `m.d_out`) before issuing pinned D2H on `vis_stream`.
bool vulcan_vision_tex_wait_from_stream(
    VulcanVisionTexCtx* ctx, void* producer_stream, std::string& err) noexcept;

#endif  // STRATA_VIT_CUDA || STRATA_AGX_VULCAN_VISION_TEX || STRATA_AGX_EXT

}  // namespace strata::agx

#ifdef STRATA_VIT_CUDA
#define STRATA_AGX_ENCB_GPU_ARGS(gpu) \
    , [](void* _p) noexcept -> const float* { return _p ? static_cast<strata_vit::VitGpu*>(_p)->cuda_last_output() : nullptr; } \
    , [](void* _p, bool _sk) noexcept { if (_p) static_cast<strata_vit::VitGpu*>(_p)->set_skip_host_d2h(_sk); } \
    , static_cast<void*>((gpu).get())
#else
#define STRATA_AGX_ENCB_GPU_ARGS(gpu)
#endif

#if defined(STRATA_AGX_VULCAN_VISION_TEX) && defined(STRATA_VIT_CUDA)
#define STRATA_AGX_VULCAN_ENCB_TRY(line, geo, o, encode, rt, gpu) \
    strata::agx::try_handle_encb_line((line), (geo), (o).min_tokens, (o).max_tokens, (encode), (rt), \
        [&](const strata_vit::ImageU8& _s, std::vector<float>& _r, int& _x, int& _y, std::string& _e) { \
            return (gpu) && strata::agx::vulcan_vision_tex_hw_enabled() && (gpu)->encode_u8_tex_hw(_s, (o).min_tokens, (o).max_tokens, _r, _x, _y, _e); \
        } STRATA_AGX_ENCB_GPU_ARGS(gpu))
#else
#define STRATA_AGX_VULCAN_ENCB_TRY(line, geo, o, encode, rt, gpu) \
    strata::agx::try_handle_encb_line((line), (geo), (o).min_tokens, (o).max_tokens, (encode), (rt), \
        strata::agx::NullEncbU8Fn{} STRATA_AGX_ENCB_GPU_ARGS(gpu))
#endif
