#pragma once
// include/strata/agx/vulcan_vision_tex_dma_vit_hook.hpp - Self-contained Vision-Tower Hook Helpers
// bridging `terminal/tools/vision/own/{vit_gpu.cu,own_reader.cpp}` and `vision_patch_delta.hpp`
// onto `VulcanVisionTexCtx` (`STRATA_VISION_TEX_HW=1|2`, default OFF).
//
// Keeps upstream hunks in `vit_gpu.h`, `vit_gpu.cu`, and `own_reader.cpp` strictly <= 4 lines each
// while preserving:
//   - I7 `#3690` `max_tokens` guard (never bypassed!)
//   - `gpu->cuda_last_output()` (`m.d_out` populated identically by `VitGpu::encode`)
//   - Explicit `vis_stream -> stream 0` GPU event fence before cuBLAS `patch_embed` (zero stream race!)
//   - Full reachability from BOTH `ENC` (`own_reader.cpp`) and `ENCB` (`vision_patch_delta.hpp`).

#if defined(STRATA_AGX_VULCAN_VISION_TEX) && defined(STRATA_VIT_CUDA)

#include "strata/agx/vision_zero_downscale.hpp"
#include "strata/agx/vulcan_vision_tex_dma_prep.hpp"

#include "image_prep.h"
#include "vit_geometry.h"

#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::agx {

inline bool vulcan_vit_check_token_budget(int tw, int th, const strata_vit::VitGeometry& g,
                                          int max_tokens, std::string& err) {
    const int align = g.align();
    if (align <= 0 || tw <= 0 || th <= 0) {
        err = "the picture has no usable size";
        return false;
    }
    const int n_expect = (tw / align) * (th / align);
    if (max_tokens > 0 && n_expect > max_tokens + max_tokens / 8 && !vision_zero_downscale_enabled()) {
        err = "the picture became " + std::to_string(n_expect) +
              " image tokens, over the limit of " + std::to_string(max_tokens) +
              " (vision.max_tokens); send a smaller picture or raise the limit";
        return false;
    }
    return true;
}

/// Prepare `m.d_ctx` `[N][3][P][P]` directly on GPU from decoded `ImageU8` via fixed-function TEX
/// and fence `vis_stream -> stream 0` so `VitGpu::encode` jumps straight to `patch_embed` GEMM.
template <typename SizeBufFn, typename GetCtxFn>
inline bool vulcan_vit_prepare_d_ctx_from_u8(
    VulcanVisionTexCtx*& tex_ctx, int device, const strata_vit::VitGeometry& g,
    const strata_vit::ImageU8& src, int min_tokens, int max_tokens,
    SizeBufFn&& size_buffers_fn, GetCtxFn&& get_d_ctx_fn,
    int& out_tw, int& out_th, std::string& err,
    VulcanTexOutDtype out_dtype = VulcanTexOutDtype::kFp32) {
    if (src.w <= 0 || src.h <= 0 || src.rgb.size() != static_cast<size_t>(src.w) * static_cast<size_t>(src.h) * 3u) {
        err = "the picture is empty";
        return false;
    }
    const int mode = vulcan_vision_tex_hw_mode();
    if (mode <= 0) return false;

    const strata_vit::Size2 t = strata_vit::prepared_size(src.w, src.h, g, min_tokens, max_tokens);
    if (!vulcan_vit_check_token_budget(t.w, t.h, g, max_tokens, err)) return false;

    const bool zero_ds = vision_zero_downscale_enabled();
    strata_vit::ImageU8 resized_tmp;
    const strata_vit::ImageU8* tex_src = &src;
    bool use_linear = false;

    if (!zero_ds && (t.w != src.w || t.h != src.h)) {
        if (mode >= 2) {
            use_linear = true;
        } else {
            // Preserve Pillow-exact bicubic resize for mode==1 when downscaling, then use point TEX
            // for normalize + 2x2-merge patch gather (zero CPU CHW/pm buffers or pageable H2D).
            strata_vit::resize_pad_ceil(src, resized_tmp, t);
            tex_src = &resized_tmp;
            use_linear = false;
        }
    }

    const VulcanTexPatchPlan plan = vulcan_tex_compute_plan(
        tex_src->w, tex_src->h, t.w, t.h, g.patch, g.merge,
        g.mean, g.stdv, out_dtype, zero_ds, use_linear);
    if (!plan.valid) {
        err = "vulcan_vision_tex: invalid patch plan";
        return false;
    }

    if (tex_ctx == nullptr) {
        tex_ctx = vulcan_vision_tex_ctx_create(device);
        if (tex_ctx == nullptr) {
            err = "vulcan_vision_tex: failed to initialize TEX context";
            return false;
        }
    }

    if (!size_buffers_fn(plan.n_patches, err)) return false;
    void* d_ctx = get_d_ctx_fn();
    if (d_ctx == nullptr) {
        err = "vulcan_vision_tex: null d_ctx buffer";
        return false;
    }

    if (!vulcan_vision_tex_prepare_rgb8(tex_ctx, tex_src->rgb.data(), plan, d_ctx, nullptr, err)) {
        return false;
    }
    // Mandatory GPU event fence: legacy stream 0 (`patch_embed` cuBLAS GEMM) MUST wait for `vis_stream`.
    if (!vulcan_vision_tex_fence_to_stream(tex_ctx, nullptr, err)) return false;

    out_tw = plan.tw;
    out_th = plan.th;
    return true;
}

/// Read raw image file bytes, attempt direct GPU-resident `nvJPEG -> VRAM -> TEX.B.P` for eligible
/// baseline JPEGs (zero CPU decode!), and fall back cleanly to `image_decode -> TEX.B.P` for PNG
/// or progressive/unsupported JPEGs.
template <typename SizeBufFn, typename GetCtxFn>
inline bool vulcan_vit_prepare_d_ctx_from_file(
    VulcanVisionTexCtx*& tex_ctx, int device, const strata_vit::VitGeometry& g,
    const std::string& img_path, int min_tokens, int max_tokens,
    SizeBufFn&& size_buffers_fn, GetCtxFn&& get_d_ctx_fn,
    int& out_tw, int& out_th, std::string& err,
    VulcanTexOutDtype out_dtype = VulcanTexOutDtype::kFp32) {
    FILE* f = std::fopen(img_path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open " + img_path;
        return false;
    }
    std::vector<uint8_t> raw;
    uint8_t tmp[1 << 16];
    size_t k = 0;
    while ((k = std::fread(tmp, 1u, sizeof(tmp), f)) > 0u) {
        raw.insert(raw.end(), tmp, tmp + k);
    }
    std::fclose(f);
    if (raw.empty()) {
        err = "the picture is empty";
        return false;
    }

    const int mode = vulcan_vision_tex_hw_mode();
    const bool zero_ds = vision_zero_downscale_enabled();

    // Direct GPU-resident baseline JPEG decode via dlopen'd libnvjpeg (zero CPU stb_image decode!).
    // Eligible when zero_downscale=1, OR 1:1 exact match, OR explicit linear mode (STRATA_VISION_TEX_HW=2).
    int jsw = 0, jsh = 0;
    if (mode >= 1 && vulcan_tex_jpeg_parse_baseline_sof(raw.data(), raw.size(), &jsw, &jsh)) {
        const strata_vit::Size2 jt = strata_vit::prepared_size(jsw, jsh, g, min_tokens, max_tokens);
        const bool direct_eligible = zero_ds || (jt.w == jsw && jt.h == jsh) || (mode >= 2);
        if (direct_eligible && jt.w > 0 && jt.h > 0) {
            if (tex_ctx == nullptr) {
                tex_ctx = vulcan_vision_tex_ctx_create(device);
            }
            if (tex_ctx != nullptr) {
                struct CbBridge {
                    const strata_vit::VitGeometry* geo;
                    int max_tok;
                    SizeBufFn* size_fn;
                    GetCtxFn* ctx_fn;
                    bool budget_rejected = false;
                } bridge{&g, max_tokens, &size_buffers_fn, &get_d_ctx_fn, false};

                auto ensure_cb = [](void* user, int tw, int th, int n_patches, void** d_out_ptr, std::string& e) -> bool {
                    auto* b = static_cast<CbBridge*>(user);
                    if (!vulcan_vit_check_token_budget(tw, th, *b->geo, b->max_tok, e)) {
                        b->budget_rejected = true;
                        return false;
                    }
                    if (!(*b->size_fn)(n_patches, e)) return false;
                    *d_out_ptr = (*b->ctx_fn)();
                    return *d_out_ptr != nullptr;
                };

                VulcanTexPatchPlan plan{};
                VulcanJpegBackend bk = VulcanJpegBackend::kNone;
                std::string nvj_err;
                if (vulcan_vision_tex_try_decode_jpeg_to_patches(
                        tex_ctx, raw.data(), raw.size(), g.patch, g.merge, g.mean, g.stdv,
                        zero_ds, jt.w, jt.h, /*allow_linear_resize=*/(mode >= 2),
                        out_dtype, ensure_cb, &bridge, plan, bk, nullptr, nvj_err)) {
                    if (!vulcan_vision_tex_fence_to_stream(tex_ctx, nullptr, err)) return false;
                    out_tw = plan.tw;
                    out_th = plan.th;
                    return true;
                }
                if (bridge.budget_rejected) {
                    err = nvj_err;
                    return false;
                }
                // Otherwise nvJPEG cleanly failed closed -> fall through to stb_image + TEX.B.P!
            }
        }
    }

    strata_vit::ImageU8 src;
    if (!strata_vit::image_decode(raw.data(), raw.size(), src, err)) return false;
    return vulcan_vit_prepare_d_ctx_from_u8(
        tex_ctx, device, g, src, min_tokens, max_tokens,
        std::forward<SizeBufFn>(size_buffers_fn), std::forward<GetCtxFn>(get_d_ctx_fn),
        out_tw, out_th, err, out_dtype);
}

/// Thin VitGpu::encode_file_tex_hw body (keeps vit_gpu.cu hook <= 5 lines).
/// `ImplT` is `strata_vit::VitGpuImpl` with `vulcan_tex_ctx`, `vulcan_prefilled_d_ctx`,
/// `vulcan_prefilled_f16`, `patch_w_f16`, `device`, `g`, `layers`, `size_buffers`, and `d_ctx`.
template <typename ImplT, typename EncodePreparedFn>
inline bool vulcan_vit_encode_file_impl(
    ImplT& m, const std::string& img_path, int min_tokens, int max_tokens,
    EncodePreparedFn&& encode_prepared_fn,
    std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
    const bool want_f16 = (m.patch_w_f16 != nullptr);
    int tw = 0, th = 0;
    const bool ok = vulcan_vit_prepare_d_ctx_from_file(
        m.vulcan_tex_ctx, m.device, m.g, img_path, min_tokens, max_tokens,
        [&](int n_patches, std::string& e) { return m.size_buffers(n_patches, e); },
        [&]() -> void* { return m.d_ctx; },
        tw, th, err, want_f16 ? VulcanTexOutDtype::kFp16 : VulcanTexOutDtype::kFp32);
    if (!ok) return false;
    static std::atomic<bool> s_logged_vision_tex_hw{false};
    if (!s_logged_vision_tex_hw.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] vision_tex_hw: active (mode=%d, patch_dtype=%s)\n",
                     vulcan_vision_tex_hw_mode(), want_f16 ? "fp16" : "fp32");
    }
    strata_vit::PreparedImage dummy{};
    dummy.w = tw;
    dummy.h = th;
    struct ResetGuard { bool& f0; bool& f1; ~ResetGuard() { f0 = false; f1 = false; } } guard{m.vulcan_prefilled_d_ctx, m.vulcan_prefilled_f16};
    m.vulcan_prefilled_d_ctx = true;
    m.vulcan_prefilled_f16 = want_f16;
    return encode_prepared_fn(dummy, rows, nx, ny, err);
}

/// Thin VitGpu::encode_u8_tex_hw body (keeps vit_gpu.cu & ENCB hooks <= 5 lines).
template <typename ImplT, typename EncodePreparedFn>
inline bool vulcan_vit_encode_u8_impl(
    ImplT& m, const strata_vit::ImageU8& src, int min_tokens, int max_tokens,
    EncodePreparedFn&& encode_prepared_fn,
    std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
    const bool want_f16 = (m.patch_w_f16 != nullptr);
    int tw = 0, th = 0;
    const bool ok = vulcan_vit_prepare_d_ctx_from_u8(
        m.vulcan_tex_ctx, m.device, m.g, src, min_tokens, max_tokens,
        [&](int n_patches, std::string& e) { return m.size_buffers(n_patches, e); },
        [&]() -> void* { return m.d_ctx; },
        tw, th, err, want_f16 ? VulcanTexOutDtype::kFp16 : VulcanTexOutDtype::kFp32);
    if (!ok) return false;
    static std::atomic<bool> s_logged_vision_tex_hw{false};
    if (!s_logged_vision_tex_hw.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] vision_tex_hw: active (mode=%d, patch_dtype=%s)\n",
                     vulcan_vision_tex_hw_mode(), want_f16 ? "fp16" : "fp32");
    }
    strata_vit::PreparedImage dummy{};
    dummy.w = tw;
    dummy.h = th;
    struct ResetGuard { bool& f0; bool& f1; ~ResetGuard() { f0 = false; f1 = false; } } guard{m.vulcan_prefilled_d_ctx, m.vulcan_prefilled_f16};
    m.vulcan_prefilled_d_ctx = true;
    m.vulcan_prefilled_f16 = want_f16;
    return encode_prepared_fn(dummy, rows, nx, ny, err);
}

}  // namespace strata::agx

#endif  // STRATA_AGX_VULCAN_VISION_TEX && STRATA_VIT_CUDA
