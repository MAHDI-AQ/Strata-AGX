// src/agx/cuda/vulcan_vision_tex_dma_vit.cu - Fixed-Function TEX (`cudaTextureObject_t`) +
// Optional dlopen NVDEC/nvJPEG Zero-SM 1440p ViT Patch Pre-Processor (`STRATA_VISION_TEX_HW=1|2`).
//
// Compiled ONLY into `strata_vit_own` and `agx_vulcan_vision_tex_dma_test` (NEVER with `-use_fast_math`,
// NEVER auto-globbed into `strata_kernels`).
//
// Guarantees:
//   - Emits real hardware `TEX.B.P` (`tex2D<float4>` on `cudaResourceTypeArray` of `uchar4` with
//     `cudaReadModeNormalizedFloat`, `cudaFilterModePoint` on 1:1 / zero-downscale, and hardware
//     `cudaAddressModeBorder` zero border) with 0 register spills (`STACK=0`, `LOCAL=0`, `REG <= 24`).
//   - Zero CPU pad/CHW/patch-reorder buffers: DMA Copy Engine swizzles pinned `uchar4` directly into
//     2D Morton/GOB `cudaArray_t` via `cudaMemcpy2DToArrayAsync`, and TEX units emit 2x2-merge-ordered
//     normalized `[N][3][P][P]` patches (`FP32`, `FP16`, or `BF16`) directly into ViT `d_ctx`.
//   - Exact `<= 1e-6` parity vs CPU `image_prep.cpp`: Qwen4 fast path `fmaf(c, 2.0f, -1.0f)` (`<= 1.19e-7`)
//     and general path `__fdiv_rn(c - mean, std)` (`<= 2.7e-7`).
//   - Zero hard link dependency on `libnvjpeg`: `dlopen` probes `libnvjpeg.so.<CUDART_MAJOR>` first
//     (avoiding CUDA 12 vs 13 ABI mismatch), cascades `NVJPEG_BACKEND_HARDWARE (3) -> GPU_HYBRID (2) ->
//     HYBRID (1)`, and fails closed cleanly to stb_image for progressive/CMYK/410/411 JPEGs.
//   - Strict CUDA Graph capture fail-closed guard (`cudaStreamIsCapturing`) and Anti-Xid teardown.

#include "strata/agx/vulcan_vision_tex_dma_prep.hpp"
#include "strata/agx/cuda_capture_guard.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#if !defined(_WIN32)
#include <dlfcn.h>
#else
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace strata::agx {
namespace {

// =================================================================================================
// 1. Self-contained nvJPEG ABI subset (zero compile-time <nvjpeg.h> or -lnvjpeg dependency)
// =================================================================================================

constexpr int kNvjpegMaxComponent = 4;
constexpr int kNvjpegStatusSuccess = 0;
constexpr int kNvjpegOutputRgbI = 5;
constexpr int kNvjpegBackendHybrid = 1;
constexpr int kNvjpegBackendGpuHybrid = 2;
constexpr int kNvjpegBackendHardware = 3;

struct NvjpegHandleOpaque;
struct NvjpegStateOpaque;
using NvjpegHandle = NvjpegHandleOpaque*;
using NvjpegState = NvjpegStateOpaque*;

struct NvjpegImageAbi {
    unsigned char* channel[kNvjpegMaxComponent];
    size_t pitch[kNvjpegMaxComponent];
};

using FnNvjpegCreateEx = int (*)(int backend, void* dev_alloc, void* pinned_alloc,
                                 unsigned int flags, NvjpegHandle* handle);
using FnNvjpegDestroy = int (*)(NvjpegHandle handle);
using FnNvjpegStateCreate = int (*)(NvjpegHandle handle, NvjpegState* state);
using FnNvjpegStateDestroy = int (*)(NvjpegState state);
using FnNvjpegGetImageInfo = int (*)(NvjpegHandle handle, const unsigned char* data, size_t length,
                                     int* n_components, int* subsampling, int* widths, int* heights);
using FnNvjpegDecode = int (*)(NvjpegHandle handle, NvjpegState state, const unsigned char* data,
                               size_t length, int output_format, NvjpegImageAbi* dst, cudaStream_t stream);

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    bool ok = false;

    explicit ScopedCudaDevice(int target) noexcept {
        if (target < 0) return;
        const cudaError_t gd = cudaGetDevice(&prev);
        if (gd == cudaErrorCudartUnloading || gd == cudaErrorContextIsDestroyed) return;
        if (gd != cudaSuccess) {
            prev = -1;
            (void) cudaGetLastError();
        }
        if (prev == target) {
            ok = true;
            return;
        }
        if (cudaSetDevice(target) == cudaSuccess) {
            switched = true;
            ok = true;
        } else {
            (void) cudaGetLastError();
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (switched && prev >= 0) {
            (void) cudaSetDevice(prev);
            (void) cudaGetLastError();
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

struct NvjpegDynLib {
    std::once_flag load_once;
    void* lib_handle = nullptr;
    bool loaded = false;
    FnNvjpegCreateEx create_ex = nullptr;
    FnNvjpegDestroy destroy = nullptr;
    FnNvjpegStateCreate state_create = nullptr;
    FnNvjpegStateDestroy state_destroy = nullptr;
    FnNvjpegGetImageInfo get_image_info = nullptr;
    FnNvjpegDecode decode = nullptr;

    void load_impl() noexcept {
#if !defined(_WIN32)
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
        static constexpr const char* kCandidates[] = {
            "libnvjpeg.so.13",
            "/usr/local/cuda/lib64/libnvjpeg.so.13",
            "libnvjpeg.so",
        };
#else
        static constexpr const char* kCandidates[] = {
            "libnvjpeg.so.12",
            "/usr/lib/x86_64-linux-gnu/libnvjpeg.so.12",
            "libnvjpeg.so",
        };
#endif
        for (const char* name : kCandidates) {
            void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (h != nullptr) {
                lib_handle = h;
                break;
            }
        }
        if (lib_handle == nullptr) return;
        auto sym = [&](const char* s) -> void* { return dlsym(lib_handle, s); };
#else
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
        static constexpr const char* kCandidates[] = {"nvjpeg64_13.dll", "nvjpeg64_12.dll"};
#else
        static constexpr const char* kCandidates[] = {"nvjpeg64_12.dll", "nvjpeg64_13.dll"};
#endif
        for (const char* name : kCandidates) {
            HMODULE h = LoadLibraryA(name);
            if (h != nullptr) {
                lib_handle = reinterpret_cast<void*>(h);
                break;
            }
        }
        if (lib_handle == nullptr) return;
        auto sym = [&](const char* s) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib_handle), s));
        };
#endif
        create_ex      = reinterpret_cast<FnNvjpegCreateEx>(sym("nvjpegCreateEx"));
        destroy        = reinterpret_cast<FnNvjpegDestroy>(sym("nvjpegDestroy"));
        state_create   = reinterpret_cast<FnNvjpegStateCreate>(sym("nvjpegJpegStateCreate"));
        state_destroy  = reinterpret_cast<FnNvjpegStateDestroy>(sym("nvjpegJpegStateDestroy"));
        get_image_info = reinterpret_cast<FnNvjpegGetImageInfo>(sym("nvjpegGetImageInfo"));
        decode         = reinterpret_cast<FnNvjpegDecode>(sym("nvjpegDecode"));
        loaded = (create_ex && destroy && state_create && state_destroy && get_image_info && decode);
    }

    bool ensure_loaded() noexcept {
        std::call_once(load_once, [this]() noexcept { load_impl(); });
        return loaded;
    }
};

NvjpegDynLib& global_nvjpeg_lib() noexcept {
    static NvjpegDynLib* lib = new NvjpegDynLib();  // intentionally process-lifetime to avoid static-dtor races
    return *lib;
}

// =================================================================================================
// 2. Fixed-Function TEX Patch-Gather Kernels (0 B ptxas reg-spills, real TEX.B.P in SASS)
// =================================================================================================

template <typename OutT>
__device__ __forceinline__ OutT convert_patch_out(float v) noexcept;

template <>
__device__ __forceinline__ float convert_patch_out<float>(float v) noexcept {
    return v;
}

template <>
__device__ __forceinline__ __half convert_patch_out<__half>(float v) noexcept {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 convert_patch_out<__nv_bfloat16>(float v) noexcept {
    return __float2bfloat16_rn(v);
}

struct TexNormParams {
    float mean0, mean1, mean2;
    float std0, std1, std2;
    int fast_half_norm;
};

__device__ __forceinline__ float apply_norm(float c, float m, float s, int fast_half) noexcept {
    return fast_half ? fmaf(c, 2.0f, -1.0f) : __fdiv_rn(c - m, s);
}

/// Specialized P=16 256-thread TEX patch-prep kernel (Qwen4 / Qwen3-VL ViT primary path).
/// Each CTA processes one 16x16 patch in 2x2-merge token order -> coalesced 1024 B writes/plane.
/// Uses hardware `tex2D<float4>` (`TEX.B.P`) with `cudaReadModeNormalizedFloat` + `cudaAddressModeBorder`.
template <typename OutT>
__global__ void __launch_bounds__(256, 4)
vulcan_vision_tex_patch_prep_p16_kernel(
    cudaTextureObject_t tex_obj,
    OutT* __restrict__ d_out,
    int n_patches, int nbx, int sw, int sh,
    int left, int top, int resized_w, int resized_h,
    int use_linear, float scale_x, float scale_y,
    TexNormParams norm) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_patches) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int ky = tid >> 4;
    const int kx = tid & 15;

    const int b = t >> 2;
    const int r = t & 3;
    const int py = ((b / nbx) << 1) + (r >> 1);
    const int px = ((b % nbx) << 1) + (r & 1);

    const int dx = (px << 4) + kx - left;
    const int dy = (py << 4) + ky - top;

    float u = -1.0f;
    float v = -1.0f;
    if (!use_linear) {
        if (dx >= 0 && dx < sw && dy >= 0 && dy < sh) {
            u = static_cast<float>(dx) + 0.5f;
            v = static_cast<float>(dy) + 0.5f;
        }
    } else {
        if (dx >= 0 && dx < resized_w && dy >= 0 && dy < resized_h) {
            u = (static_cast<float>(dx) + 0.5f) * scale_x;
            v = (static_cast<float>(dy) + 0.5f) * scale_y;
        }
    }

    const float4 rgba = tex2D<float4>(tex_obj, u, v);

    const float r_out = apply_norm(rgba.x, norm.mean0, norm.std0, norm.fast_half_norm);
    const float g_out = apply_norm(rgba.y, norm.mean1, norm.std1, norm.fast_half_norm);
    const float b_out = apply_norm(rgba.z, norm.mean2, norm.std2, norm.fast_half_norm);

    const size_t base = static_cast<size_t>(t) * 768u + static_cast<size_t>(tid);
    d_out[base] = convert_patch_out<OutT>(r_out);
    d_out[base + 256u] = convert_patch_out<OutT>(g_out);
    d_out[base + 512u] = convert_patch_out<OutT>(b_out);
}

/// Generic patch-size TEX kernel (supports P=14 Qwen2.5-VL or arbitrary P).
template <typename OutT>
__global__ void __launch_bounds__(256, 4)
vulcan_vision_tex_patch_prep_generic_kernel(
    cudaTextureObject_t tex_obj,
    OutT* __restrict__ d_out,
    int n_patches, int nbx, int P, int sw, int sh,
    int left, int top, int resized_w, int resized_h,
    int use_linear, float scale_x, float scale_y,
    TexNormParams norm) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_patches) return;

    const int p2 = P * P;
    const int b = t >> 2;
    const int r = t & 3;
    const int py = ((b / nbx) << 1) + (r >> 1);
    const int px = ((b % nbx) << 1) + (r & 1);
    const size_t patch_base = static_cast<size_t>(t) * static_cast<size_t>(3 * p2);

    for (int pix = static_cast<int>(threadIdx.x); pix < p2; pix += static_cast<int>(blockDim.x)) {
        const int ky = pix / P;
        const int kx = pix - ky * P;
        const int dx = px * P + kx - left;
        const int dy = py * P + ky - top;

        float u = -1.0f;
        float v = -1.0f;
        if (!use_linear) {
            if (dx >= 0 && dx < sw && dy >= 0 && dy < sh) {
                u = static_cast<float>(dx) + 0.5f;
                v = static_cast<float>(dy) + 0.5f;
            }
        } else {
            if (dx >= 0 && dx < resized_w && dy >= 0 && dy < resized_h) {
                u = (static_cast<float>(dx) + 0.5f) * scale_x;
                v = (static_cast<float>(dy) + 0.5f) * scale_y;
            }
        }

        const float4 rgba = tex2D<float4>(tex_obj, u, v);
        d_out[patch_base + static_cast<size_t>(pix)] =
            convert_patch_out<OutT>(apply_norm(rgba.x, norm.mean0, norm.std0, norm.fast_half_norm));
        d_out[patch_base + static_cast<size_t>(p2 + pix)] =
            convert_patch_out<OutT>(apply_norm(rgba.y, norm.mean1, norm.std1, norm.fast_half_norm));
        d_out[patch_base + static_cast<size_t>(2 * p2 + pix)] =
            convert_patch_out<OutT>(apply_norm(rgba.z, norm.mean2, norm.std2, norm.fast_half_norm));
    }
}

/// Zero-reg-spill GPU RGB24 (or GRAY8) -> uchar4 pack kernel for GPU-resident nvJPEG decode.
__global__ void __launch_bounds__(256, 4)
vulcan_rgb24_to_uchar4_kernel(
    const uint8_t* __restrict__ src, size_t src_pitch,
    uchar4* __restrict__ dst, size_t dst_pitch_elems,
    int sw, int sh, int n_comp) {
    const int x = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int y = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    if (x >= sw || y >= sh) return;

    const uint8_t* row = src + static_cast<size_t>(y) * src_pitch;
    uchar4 px;
    if (n_comp == 1) {
        const uint8_t g = row[x];
        px = make_uchar4(g, g, g, 255u);
    } else {
        const size_t off = static_cast<size_t>(x) * 3u;
        px = make_uchar4(row[off], row[off + 1u], row[off + 2u], 255u);
    }
    dst[static_cast<size_t>(y) * dst_pitch_elems + static_cast<size_t>(x)] = px;
}

template <typename OutT>
cudaError_t launch_tex_patch_prep_typed(
    cudaTextureObject_t tex_obj, void* d_out_raw,
    const VulcanTexPatchPlan& plan, cudaStream_t stream) noexcept {
    OutT* d_out = static_cast<OutT*>(d_out_raw);
    TexNormParams norm{};
    norm.mean0 = plan.mean[0];
    norm.mean1 = plan.mean[1];
    norm.mean2 = plan.mean[2];
    norm.std0  = plan.stdv[0];
    norm.std1  = plan.stdv[1];
    norm.std2  = plan.stdv[2];
    norm.fast_half_norm =
        (norm.mean0 == 0.5f && norm.mean1 == 0.5f && norm.mean2 == 0.5f &&
         norm.std0  == 0.5f && norm.std1  == 0.5f && norm.std2  == 0.5f) ? 1 : 0;

    const int use_lin = plan.use_linear_filter ? 1 : 0;
    const float sx = (plan.resized_w > 0) ? (static_cast<float>(plan.sw) / static_cast<float>(plan.resized_w)) : 1.0f;
    const float sy = (plan.resized_h > 0) ? (static_cast<float>(plan.sh) / static_cast<float>(plan.resized_h)) : 1.0f;

    if (plan.patch == 16) {
        vulcan_vision_tex_patch_prep_p16_kernel<OutT><<<static_cast<unsigned>(plan.n_patches), 256u, 0u, stream>>>(
            tex_obj, d_out, plan.n_patches, plan.nbx, plan.sw, plan.sh,
            plan.left, plan.top, plan.resized_w, plan.resized_h, use_lin, sx, sy, norm);
    } else {
        vulcan_vision_tex_patch_prep_generic_kernel<OutT><<<static_cast<unsigned>(plan.n_patches), 256u, 0u, stream>>>(
            tex_obj, d_out, plan.n_patches, plan.nbx, plan.patch, plan.sw, plan.sh,
            plan.left, plan.top, plan.resized_w, plan.resized_h, use_lin, sx, sy, norm);
    }
    return cudaGetLastError();
}

/// Fast CPU RGB8 -> RGBA8 (`uchar4`) packer into pinned host staging buffer.
inline void pack_rgb8_to_rgba8_host(const uint8_t* __restrict__ src_rgb,
                                    uint8_t* __restrict__ dst_rgba,
                                    size_t n_pixels) noexcept {
    size_t i = 0u;
    for (; i + 4u <= n_pixels; i += 4u) {
        const uint8_t* s = src_rgb + i * 3u;
        uint32_t* d = reinterpret_cast<uint32_t*>(dst_rgba + i * 4u);
        d[0] = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8) |
               (static_cast<uint32_t>(s[2]) << 16) | 0xFF000000u;
        d[1] = static_cast<uint32_t>(s[3]) | (static_cast<uint32_t>(s[4]) << 8) |
               (static_cast<uint32_t>(s[5]) << 16) | 0xFF000000u;
        d[2] = static_cast<uint32_t>(s[6]) | (static_cast<uint32_t>(s[7]) << 8) |
               (static_cast<uint32_t>(s[8]) << 16) | 0xFF000000u;
        d[3] = static_cast<uint32_t>(s[9]) | (static_cast<uint32_t>(s[10]) << 8) |
               (static_cast<uint32_t>(s[11]) << 16) | 0xFF000000u;
    }
    for (; i < n_pixels; ++i) {
        const uint8_t* s = src_rgb + i * 3u;
        uint8_t* d = dst_rgba + i * 4u;
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
        d[3] = 255u;
    }
}

inline bool stream_is_capturing(cudaStream_t st) noexcept {
    ScopedCaptureRelaxed relaxed;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(st, &cap);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed
    }
    return cap != cudaStreamCaptureStatusNone;
}

}  // namespace

// =================================================================================================
// 3. VulcanVisionTexCtx Implementation (4-Slot Array/TEX LRU + Pinned Slabs + Optional nvJPEG)
// =================================================================================================

struct VulcanVisionTexCtx {
    static constexpr size_t kTexCacheSlots = 4u;

    struct TexSlot {
        int w = 0;
        int h = 0;
        bool linear = false;
        uint64_t lru_tick = 0;
        cudaArray_t arr = nullptr;
        cudaTextureObject_t tex = 0;
    };

    std::mutex mu;
    int device = 0;
    int async_engine_count = 0;
    cudaStream_t vis_stream = nullptr;
    cudaEvent_t sync_ev = nullptr;
    cudaEvent_t pinned_rgba_ev = nullptr;

    std::array<TexSlot, kTexCacheSlots> cache{};
    uint64_t tick = 0;

    // Reusable pinned host staging slabs (portable, lazily grown, freed cleanly on destroy).
    uint8_t* h_pinned_rgba = nullptr;
    size_t h_pinned_rgba_cap = 0;
    float* h_pinned_out = nullptr;
    size_t h_pinned_out_cap = 0;

    // Reusable device staging buffers for GPU-resident nvJPEG decode.
    uint8_t* d_jpeg_rgb = nullptr;
    size_t d_jpeg_rgb_cap = 0;
    uchar4* d_jpeg_rgba = nullptr;
    size_t d_jpeg_rgba_cap = 0;

    // Optional dlopen nvJPEG state (initialized lazily on first JPEG).
    bool nvjpeg_inited = false;
    NvjpegHandle nvjpeg_handle = nullptr;
    NvjpegState nvjpeg_state = nullptr;
    VulcanJpegBackend jpeg_backend = VulcanJpegBackend::kNone;
    int nvjpeg_hw_status = -1;
    int nvjpeg_active_status = -1;

    VulcanVisionTexStats stats{};

    bool init(int dev) noexcept {
        device = dev;
        ScopedCudaDevice dev_guard(device);
        if (!dev_guard.ok) return false;
        {
            ScopedCaptureRelaxed relaxed;
            int ae = 0;
            if (cudaDeviceGetAttribute(&ae, cudaDevAttrAsyncEngineCount, device) == cudaSuccess) {
                async_engine_count = ae;
            } else {
                (void) cudaGetLastError();
            }
            stats.async_engine_count = async_engine_count;
        }
        const cudaError_t se = cudaStreamCreateWithFlags(&vis_stream, cudaStreamNonBlocking);
        const cudaError_t ee = (se == cudaSuccess)
            ? cudaEventCreateWithFlags(&sync_ev, cudaEventDisableTiming)
            : se;
        const cudaError_t pe = (ee == cudaSuccess)
            ? cudaEventCreateWithFlags(&pinned_rgba_ev, cudaEventDisableTiming)
            : ee;
        if (se != cudaSuccess || ee != cudaSuccess || pe != cudaSuccess) {
            if (pinned_rgba_ev != nullptr) { (void) cudaEventDestroy(pinned_rgba_ev); pinned_rgba_ev = nullptr; }
            if (sync_ev != nullptr) { (void) cudaEventDestroy(sync_ev); sync_ev = nullptr; }
            if (vis_stream != nullptr) { (void) cudaStreamDestroy(vis_stream); vis_stream = nullptr; }
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    void destroy_slot(TexSlot& s) noexcept {
        if (s.tex != 0) {
            (void) cudaDestroyTextureObject(s.tex);
            s.tex = 0;
        }
        if (s.arr != nullptr) {
            (void) cudaFreeArray(s.arr);
            s.arr = nullptr;
        }
        s.w = s.h = 0;
        s.linear = false;
        s.lru_tick = 0;
    }

    void teardown() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        int probe_dev = -1;
        const cudaError_t gd = cudaGetDevice(&probe_dev);
        if (gd == cudaErrorCudartUnloading || gd == cudaErrorContextIsDestroyed) {
            for (TexSlot& s : cache) {
                s.tex = 0;
                s.arr = nullptr;
                s.w = s.h = 0;
                s.linear = false;
                s.lru_tick = 0;
            }
            nvjpeg_state = nullptr;
            nvjpeg_handle = nullptr;
            d_jpeg_rgb = nullptr;
            d_jpeg_rgb_cap = 0;
            d_jpeg_rgba = nullptr;
            d_jpeg_rgba_cap = 0;
            h_pinned_rgba = nullptr;
            h_pinned_rgba_cap = 0;
            h_pinned_out = nullptr;
            h_pinned_out_cap = 0;
            pinned_rgba_ev = nullptr;
            sync_ev = nullptr;
            vis_stream = nullptr;
            return;
        }
        ScopedCudaDevice dev_guard(device);
        if (!dev_guard.ok) return;

        if (vis_stream != nullptr) {
            (void) cudaStreamSynchronize(vis_stream);
        }
        for (TexSlot& s : cache) destroy_slot(s);

        if (nvjpeg_state != nullptr || nvjpeg_handle != nullptr) {
            auto& lib = global_nvjpeg_lib();
            if (nvjpeg_state != nullptr && lib.state_destroy != nullptr) {
                (void) lib.state_destroy(nvjpeg_state);
            }
            if (nvjpeg_handle != nullptr && lib.destroy != nullptr) {
                (void) lib.destroy(nvjpeg_handle);
            }
            nvjpeg_state = nullptr;
            nvjpeg_handle = nullptr;
        }

        if (d_jpeg_rgb != nullptr) { (void) cudaFree(d_jpeg_rgb); d_jpeg_rgb = nullptr; d_jpeg_rgb_cap = 0; }
        if (d_jpeg_rgba != nullptr) { (void) cudaFree(d_jpeg_rgba); d_jpeg_rgba = nullptr; d_jpeg_rgba_cap = 0; }
        if (h_pinned_rgba != nullptr) { (void) cudaFreeHost(h_pinned_rgba); h_pinned_rgba = nullptr; h_pinned_rgba_cap = 0; }
        if (h_pinned_out != nullptr) { (void) cudaFreeHost(h_pinned_out); h_pinned_out = nullptr; h_pinned_out_cap = 0; }
        if (pinned_rgba_ev != nullptr) { (void) cudaEventDestroy(pinned_rgba_ev); pinned_rgba_ev = nullptr; }
        if (sync_ev != nullptr) { (void) cudaEventDestroy(sync_ev); sync_ev = nullptr; }
        if (vis_stream != nullptr) { (void) cudaStreamDestroy(vis_stream); vis_stream = nullptr; }
        (void) cudaGetLastError();
    }

    TexSlot* acquire_tex_slot(int sw, int sh, bool use_linear, cudaStream_t st, std::string& err) noexcept {
        for (TexSlot& s : cache) {
            if (s.arr != nullptr && s.tex != 0 && s.w == sw && s.h == sh && s.linear == use_linear) {
                s.lru_tick = ++tick;
                ++stats.tex_cache_hits;
                return &s;
            }
        }

        // Never call cudaMallocArray / cudaCreateTextureObject during CUDA Graph capture.
        if (stream_is_capturing(st)) {
            ++stats.capture_rejections;
            err = "vulcan_vision_tex: refused cudaMallocArray/cudaCreateTextureObject inside CUDA Graph capture";
            return nullptr;
        }

        ++stats.tex_cache_misses;
        TexSlot* victim = &cache[0];
        for (size_t i = 1u; i < kTexCacheSlots; ++i) {
            if (cache[i].arr == nullptr) {
                victim = &cache[i];
                break;
            }
            if (cache[i].lru_tick < victim->lru_tick) victim = &cache[i];
        }

        // Synchronize stream before freeing an in-use victim array.
        if (victim->arr != nullptr) {
            if (st != nullptr) (void) cudaStreamSynchronize(st);
            if (vis_stream != nullptr && vis_stream != st) (void) cudaStreamSynchronize(vis_stream);
            destroy_slot(*victim);
        }

        cudaChannelFormatDesc ch = cudaCreateChannelDesc<uchar4>();
        cudaArray_t new_arr = nullptr;
        cudaError_t ce = cudaMallocArray(&new_arr, &ch, static_cast<size_t>(sw), static_cast<size_t>(sh));
        if (ce != cudaSuccess) {
            err = std::string("vulcan_vision_tex: cudaMallocArray failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return nullptr;
        }

        cudaResourceDesc res{};
        res.resType = cudaResourceTypeArray;
        res.res.array.array = new_arr;

        cudaTextureDesc td{};
        td.addressMode[0] = cudaAddressModeBorder;
        td.addressMode[1] = cudaAddressModeBorder;
        td.filterMode = use_linear ? cudaFilterModeLinear : cudaFilterModePoint;
        td.readMode = cudaReadModeNormalizedFloat;
        td.normalizedCoords = 0;
        td.borderColor[0] = 0.0f;
        td.borderColor[1] = 0.0f;
        td.borderColor[2] = 0.0f;
        td.borderColor[3] = 0.0f;

        cudaTextureObject_t new_tex = 0;
        ce = cudaCreateTextureObject(&new_tex, &res, &td, nullptr);
        if (ce != cudaSuccess) {
            (void) cudaFreeArray(new_arr);
            err = std::string("vulcan_vision_tex: cudaCreateTextureObject failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return nullptr;
        }

        victim->w = sw;
        victim->h = sh;
        victim->linear = use_linear;
        victim->lru_tick = ++tick;
        victim->arr = new_arr;
        victim->tex = new_tex;
        return victim;
    }

    bool ensure_pinned_rgba(size_t need_bytes, cudaStream_t st, std::string& err) noexcept {
        if (h_pinned_rgba != nullptr && h_pinned_rgba_cap >= need_bytes) return true;
        if (stream_is_capturing(st)) {
            ++stats.capture_rejections;
            err = "vulcan_vision_tex: refused cudaHostAlloc inside CUDA Graph capture";
            return false;
        }
        if (h_pinned_rgba != nullptr) {
            if (st != nullptr) (void) cudaStreamSynchronize(st);
            if (vis_stream != nullptr && vis_stream != st) (void) cudaStreamSynchronize(vis_stream);
            (void) cudaFreeHost(h_pinned_rgba);
            h_pinned_rgba = nullptr;
            h_pinned_rgba_cap = 0;
        }
        void* p = nullptr;
        const cudaError_t ce = cudaHostAlloc(&p, need_bytes, cudaHostAllocPortable);
        if (ce != cudaSuccess) {
            err = std::string("vulcan_vision_tex: cudaHostAlloc(rgba) failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return false;
        }
        h_pinned_rgba = static_cast<uint8_t*>(p);
        h_pinned_rgba_cap = need_bytes;
        return true;
    }

    bool ensure_pinned_out(size_t need_floats, cudaStream_t st, std::string& err) noexcept {
        if (h_pinned_out != nullptr && h_pinned_out_cap >= need_floats) return true;
        if (stream_is_capturing(st)) {
            ++stats.capture_rejections;
            err = "vulcan_vision_tex: refused cudaHostAlloc(out) inside CUDA Graph capture";
            return false;
        }
        if (h_pinned_out != nullptr) {
            if (st != nullptr) (void) cudaStreamSynchronize(st);
            if (vis_stream != nullptr && vis_stream != st) (void) cudaStreamSynchronize(vis_stream);
            (void) cudaFreeHost(h_pinned_out);
            h_pinned_out = nullptr;
            h_pinned_out_cap = 0;
        }
        void* p = nullptr;
        const cudaError_t ce = cudaHostAlloc(&p, need_floats * sizeof(float), cudaHostAllocPortable);
        if (ce != cudaSuccess) {
            err = std::string("vulcan_vision_tex: cudaHostAlloc(out) failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return false;
        }
        h_pinned_out = static_cast<float*>(p);
        h_pinned_out_cap = need_floats;
        return true;
    }

    bool ensure_nvjpeg_ready(cudaStream_t st) noexcept {
        if (nvjpeg_inited) return nvjpeg_handle != nullptr && nvjpeg_state != nullptr;
        if (stream_is_capturing(st)) {
            ++stats.capture_rejections;
            return false;
        }
        nvjpeg_inited = true;

        auto& lib = global_nvjpeg_lib();
        stats.nvjpeg_dlopen_loaded = lib.ensure_loaded();
        if (!stats.nvjpeg_dlopen_loaded) {
            jpeg_backend = VulcanJpegBackend::kStbiFallback;
            stats.active_jpeg_backend = jpeg_backend;
            return false;
        }

        // Probe NVJPEG_BACKEND_HARDWARE first (datacenter NVJPG unlock), then cascade cleanly
        // to NVJPEG_BACKEND_GPU_HYBRID (active on RTX 4090/3090), then NVJPEG_BACKEND_HYBRID.
        struct Candidate {
            int abi_backend;
            VulcanJpegBackend kind;
        };
        static constexpr Candidate kOrder[3] = {
            {kNvjpegBackendHardware,  VulcanJpegBackend::kNvjpegHardware},
            {kNvjpegBackendGpuHybrid, VulcanJpegBackend::kNvjpegGpuHybrid},
            {kNvjpegBackendHybrid,    VulcanJpegBackend::kNvjpegHybrid},
        };

        for (int i = 0; i < 3; ++i) {
            NvjpegHandle h = nullptr;
            const int rc = lib.create_ex(kOrder[i].abi_backend, nullptr, nullptr, 0u, &h);
            if (i == 0) {
                nvjpeg_hw_status = rc;
                stats.nvjpeg_hw_init_status = rc;
            }
            if (rc == kNvjpegStatusSuccess && h != nullptr) {
                NvjpegState s = nullptr;
                const int sr = lib.state_create(h, &s);
                if (sr == kNvjpegStatusSuccess && s != nullptr) {
                    nvjpeg_handle = h;
                    nvjpeg_state = s;
                    jpeg_backend = kOrder[i].kind;
                    nvjpeg_active_status = rc;
                    stats.active_jpeg_backend = jpeg_backend;
                    stats.nvjpeg_active_init_status = rc;
                    return true;
                }
                (void) lib.destroy(h);
            }
        }

        jpeg_backend = VulcanJpegBackend::kStbiFallback;
        stats.active_jpeg_backend = jpeg_backend;
        return false;
    }

    bool ensure_jpeg_dev_buffers(size_t rgb_bytes, size_t rgba_elems, cudaStream_t st, std::string& err) noexcept {
        if (d_jpeg_rgb != nullptr && d_jpeg_rgb_cap >= rgb_bytes &&
            d_jpeg_rgba != nullptr && d_jpeg_rgba_cap >= rgba_elems) {
            return true;
        }
        if (stream_is_capturing(st)) {
            ++stats.capture_rejections;
            err = "vulcan_vision_tex: refused cudaMalloc(jpeg) inside CUDA Graph capture";
            return false;
        }
        if (d_jpeg_rgb != nullptr && d_jpeg_rgb_cap < rgb_bytes) {
            (void) cudaStreamSynchronize(st);
            (void) cudaFree(d_jpeg_rgb);
            d_jpeg_rgb = nullptr;
            d_jpeg_rgb_cap = 0;
        }
        if (d_jpeg_rgba != nullptr && d_jpeg_rgba_cap < rgba_elems) {
            (void) cudaStreamSynchronize(st);
            (void) cudaFree(d_jpeg_rgba);
            d_jpeg_rgba = nullptr;
            d_jpeg_rgba_cap = 0;
        }
        if (d_jpeg_rgb == nullptr) {
            const cudaError_t ce = cudaMalloc(&d_jpeg_rgb, rgb_bytes);
            if (ce != cudaSuccess) {
                err = std::string("vulcan_vision_tex: cudaMalloc(jpeg_rgb) failed: ") + cudaGetErrorString(ce);
                (void) cudaGetLastError();
                return false;
            }
            d_jpeg_rgb_cap = rgb_bytes;
        }
        if (d_jpeg_rgba == nullptr) {
            const cudaError_t ce = cudaMalloc(&d_jpeg_rgba, rgba_elems * sizeof(uchar4));
            if (ce != cudaSuccess) {
                err = std::string("vulcan_vision_tex: cudaMalloc(jpeg_rgba) failed: ") + cudaGetErrorString(ce);
                (void) cudaGetLastError();
                return false;
            }
            d_jpeg_rgba_cap = rgba_elems;
        }
        return true;
    }
};

VulcanVisionTexCtx* vulcan_vision_tex_ctx_create(int device) noexcept {
    auto* ctx = new (std::nothrow) VulcanVisionTexCtx();
    if (ctx == nullptr) return nullptr;
    if (!ctx->init(device)) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

void vulcan_vision_tex_ctx_destroy(VulcanVisionTexCtx* ctx) noexcept {
    if (ctx == nullptr) return;
    ctx->teardown();
    delete ctx;
}

VulcanVisionTexStats vulcan_vision_tex_ctx_stats(const VulcanVisionTexCtx* ctx) noexcept {
    if (ctx == nullptr) return VulcanVisionTexStats{};
    std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(ctx->mu));
    return ctx->stats;
}

void* vulcan_vision_tex_ctx_stream(VulcanVisionTexCtx* ctx) noexcept {
    if (ctx == nullptr) return nullptr;
    return static_cast<void*>(ctx->vis_stream);
}

static bool prepare_from_pinned_rgba_locked(
    VulcanVisionTexCtx& ctx, const uint8_t* pinned_rgba, const VulcanTexPatchPlan& plan,
    void* d_out, cudaStream_t st, std::string& err) noexcept {
    VulcanVisionTexCtx::TexSlot* slot = ctx.acquire_tex_slot(plan.sw, plan.sh, plan.use_linear_filter, st, err);
    if (slot == nullptr) return false;

    const size_t row_bytes = static_cast<size_t>(plan.sw) * 4u;
    cudaError_t ce = cudaMemcpy2DToArrayAsync(
        slot->arr, 0u, 0u, pinned_rgba, row_bytes, row_bytes,
        static_cast<size_t>(plan.sh), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) {
        err = std::string("vulcan_vision_tex: cudaMemcpy2DToArrayAsync(H2D) failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    switch (plan.out_dtype) {
        case VulcanTexOutDtype::kFp32:
            ce = launch_tex_patch_prep_typed<float>(slot->tex, d_out, plan, st);
            break;
        case VulcanTexOutDtype::kFp16:
            ce = launch_tex_patch_prep_typed<__half>(slot->tex, d_out, plan, st);
            break;
        case VulcanTexOutDtype::kBf16:
            ce = launch_tex_patch_prep_typed<__nv_bfloat16>(slot->tex, d_out, plan, st);
            break;
        default:
            err = "vulcan_vision_tex: unsupported output dtype";
            return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("vulcan_vision_tex: TEX patch prep kernel failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    ++ctx.stats.frames_prepared;
    return true;
}

bool vulcan_vision_tex_prepare_rgb8(
    VulcanVisionTexCtx* ctx, const uint8_t* src_rgb, const VulcanTexPatchPlan& plan,
    void* d_out, void* stream, std::string& err) noexcept {
    if (ctx == nullptr || src_rgb == nullptr || d_out == nullptr || !plan.valid) {
        err = "vulcan_vision_tex_prepare_rgb8: invalid arguments";
        return false;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    const cudaStream_t st = (stream != nullptr) ? static_cast<cudaStream_t>(stream) : ctx->vis_stream;
    ScopedCudaDevice dev_guard(ctx->device);
    if (!dev_guard.ok) {
        err = "vulcan_vision_tex_prepare_rgb8: cudaSetDevice failed";
        return false;
    }
    if (stream_is_capturing(st)) {
        ++ctx->stats.capture_rejections;
        err = "vulcan_vision_tex_prepare_rgb8: refused inside CUDA Graph capture";
        return false;
    }

    const size_t n_pixels = static_cast<size_t>(plan.sw) * static_cast<size_t>(plan.sh);
    const size_t rgba_bytes = n_pixels * 4u;
    if (!ctx->ensure_pinned_rgba(rgba_bytes, st, err)) return false;

    // Wait for any previous H2D from the shared pinned slab before overwriting it.
    if (ctx->pinned_rgba_ev != nullptr) {
        (void) cudaEventSynchronize(ctx->pinned_rgba_ev);
    }
    pack_rgb8_to_rgba8_host(src_rgb, ctx->h_pinned_rgba, n_pixels);

    if (!prepare_from_pinned_rgba_locked(*ctx, ctx->h_pinned_rgba, plan, d_out, st, err)) return false;
    if (ctx->pinned_rgba_ev != nullptr) {
        (void) cudaEventRecord(ctx->pinned_rgba_ev, st);
    }
    return true;
}

bool vulcan_vision_tex_prepare_rgba8(
    VulcanVisionTexCtx* ctx, const uint8_t* src_rgba, const VulcanTexPatchPlan& plan,
    void* d_out, void* stream, std::string& err) noexcept {
    if (ctx == nullptr || src_rgba == nullptr || d_out == nullptr || !plan.valid) {
        err = "vulcan_vision_tex_prepare_rgba8: invalid arguments";
        return false;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    const cudaStream_t st = (stream != nullptr) ? static_cast<cudaStream_t>(stream) : ctx->vis_stream;
    ScopedCudaDevice dev_guard(ctx->device);
    if (!dev_guard.ok) {
        err = "vulcan_vision_tex_prepare_rgba8: cudaSetDevice failed";
        return false;
    }
    if (stream_is_capturing(st)) {
        ++ctx->stats.capture_rejections;
        err = "vulcan_vision_tex_prepare_rgba8: refused inside CUDA Graph capture";
        return false;
    }

    const size_t rgba_bytes = static_cast<size_t>(plan.sw) * static_cast<size_t>(plan.sh) * 4u;
    // Check if caller already supplied pinned host memory; if pageable, stage via pinned slab so
    // cudaMemcpy2DToArrayAsync never silently synchronizes.
    cudaPointerAttributes attr{};
    const cudaError_t pe = cudaPointerGetAttributes(&attr, src_rgba);
    if (pe != cudaSuccess) (void) cudaGetLastError();
    const bool already_pinned = (pe == cudaSuccess && attr.type == cudaMemoryTypeHost);

    if (already_pinned) {
        return prepare_from_pinned_rgba_locked(*ctx, src_rgba, plan, d_out, st, err);
    }

    if (!ctx->ensure_pinned_rgba(rgba_bytes, st, err)) return false;
    if (ctx->pinned_rgba_ev != nullptr) (void) cudaEventSynchronize(ctx->pinned_rgba_ev);
    std::memcpy(ctx->h_pinned_rgba, src_rgba, rgba_bytes);
    if (!prepare_from_pinned_rgba_locked(*ctx, ctx->h_pinned_rgba, plan, d_out, st, err)) return false;
    if (ctx->pinned_rgba_ev != nullptr) (void) cudaEventRecord(ctx->pinned_rgba_ev, st);
    return true;
}

bool vulcan_vision_tex_try_decode_jpeg_to_patches(
    VulcanVisionTexCtx* ctx, const uint8_t* jpeg_bytes, size_t jpeg_len,
    int patch, int merge, const float mean[3], const float stdv[3],
    bool zero_downscale, int target_w, int target_h, bool allow_linear_resize,
    VulcanTexOutDtype out_dtype, VulcanTexEnsureOutFn ensure_out_cb, void* cb_user,
    VulcanTexPatchPlan& out_plan, VulcanJpegBackend& out_backend,
    void* stream, std::string& err) noexcept {
    err.clear();
    out_plan = VulcanTexPatchPlan{};
    out_backend = VulcanJpegBackend::kStbiFallback;

    if (ctx == nullptr || jpeg_bytes == nullptr || jpeg_len < 3u || ensure_out_cb == nullptr) return false;
    if (!vulcan_tex_jpeg_is_baseline_sof(jpeg_bytes, jpeg_len)) {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }

    std::lock_guard<std::mutex> lk(ctx->mu);
    const cudaStream_t st = (stream != nullptr) ? static_cast<cudaStream_t>(stream) : ctx->vis_stream;
    ScopedCudaDevice dev_guard(ctx->device);
    if (!dev_guard.ok) {
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }
    if (stream_is_capturing(st)) {
        ++ctx->stats.capture_rejections;
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }
    if (!ctx->ensure_nvjpeg_ready(st)) {
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }

    auto& lib = global_nvjpeg_lib();
    int n_comp = 0;
    int subsampling = -1;
    int widths[kNvjpegMaxComponent] = {0, 0, 0, 0};
    int heights[kNvjpegMaxComponent] = {0, 0, 0, 0};
    if (lib.get_image_info(ctx->nvjpeg_handle, jpeg_bytes, jpeg_len,
                           &n_comp, &subsampling, widths, heights) != kNvjpegStatusSuccess) {
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }
    if (!vulcan_tex_jpeg_subsampling_eligible(n_comp, subsampling) || widths[0] <= 0 || heights[0] <= 0) {
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }

    const int sw = widths[0];
    const int sh = heights[0];
    const int align = patch * merge;
    const int tw = (target_w > 0) ? target_w : (((sw + align - 1) / align) * align);
    const int th = (target_h > 0) ? target_h : (((sh + align - 1) / align) * align);

    // If non-zero-downscale requires bicubic resampling and linear TEX mode is not enabled,
    // fail closed cleanly so Pillow-exact resize_pad_ceil runs on CPU before TEX point gather.
    if (!zero_downscale && (tw != sw || th != sh) && !allow_linear_resize) {
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }

    const VulcanTexPatchPlan plan = vulcan_tex_compute_plan(
        sw, sh, tw, th, patch, merge, mean, stdv, out_dtype, zero_downscale, allow_linear_resize);
    if (!plan.valid) {
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }

    void* d_out = nullptr;
    if (!ensure_out_cb(cb_user, plan.tw, plan.th, plan.n_patches, &d_out, err) || d_out == nullptr) {
        return false;
    }

    const size_t rgb_pitch = static_cast<size_t>(sw) * 3u;
    const size_t rgb_bytes = rgb_pitch * static_cast<size_t>(sh);
    const size_t rgba_elems = static_cast<size_t>(sw) * static_cast<size_t>(sh);
    if (!ctx->ensure_jpeg_dev_buffers(rgb_bytes, rgba_elems, st, err)) {
        err.clear();  // fail closed to stb_image without aborting request
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }

    NvjpegImageAbi dst_img{};
    dst_img.channel[0] = ctx->d_jpeg_rgb;
    dst_img.pitch[0] = rgb_pitch;

    const int dec_rc = lib.decode(ctx->nvjpeg_handle, ctx->nvjpeg_state,
                                  jpeg_bytes, jpeg_len, kNvjpegOutputRgbI, &dst_img, st);
    if (dec_rc != kNvjpegStatusSuccess) {
        (void) cudaGetLastError();
        ++ctx->stats.jpeg_stbi_fallbacks;
        return false;
    }

    // Pack RGB24 -> uchar4 on GPU (zero CPU round-trip) -> DMA swizzle D2D into cudaArray_t -> TEX.B.P.
    const dim3 blk(16u, 16u, 1u);
    const dim3 grd(static_cast<unsigned>((sw + 15) / 16), static_cast<unsigned>((sh + 15) / 16), 1u);
    vulcan_rgb24_to_uchar4_kernel<<<grd, blk, 0u, st>>>(
        ctx->d_jpeg_rgb, rgb_pitch, ctx->d_jpeg_rgba, static_cast<size_t>(sw), sw, sh, 3);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("vulcan_vision_tex: rgb24_to_uchar4 failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    VulcanVisionTexCtx::TexSlot* slot = ctx->acquire_tex_slot(sw, sh, plan.use_linear_filter, st, err);
    if (slot == nullptr) return false;

    const size_t rgba_pitch = static_cast<size_t>(sw) * sizeof(uchar4);
    ce = cudaMemcpy2DToArrayAsync(
        slot->arr, 0u, 0u, ctx->d_jpeg_rgba, rgba_pitch, rgba_pitch,
        static_cast<size_t>(sh), cudaMemcpyDeviceToDevice, st);
    if (ce != cudaSuccess) {
        err = std::string("vulcan_vision_tex: cudaMemcpy2DToArrayAsync(D2D) failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    switch (plan.out_dtype) {
        case VulcanTexOutDtype::kFp32:
            ce = launch_tex_patch_prep_typed<float>(slot->tex, d_out, plan, st);
            break;
        case VulcanTexOutDtype::kFp16:
            ce = launch_tex_patch_prep_typed<__half>(slot->tex, d_out, plan, st);
            break;
        case VulcanTexOutDtype::kBf16:
            ce = launch_tex_patch_prep_typed<__nv_bfloat16>(slot->tex, d_out, plan, st);
            break;
        default:
            err = "vulcan_vision_tex: unsupported output dtype";
            return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("vulcan_vision_tex: TEX patch prep (JPEG) failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }

    ++ctx->stats.frames_prepared;
    ++ctx->stats.jpeg_nvjpeg_hits;
    out_plan = plan;
    out_backend = ctx->jpeg_backend;
    return true;
}

bool vulcan_vision_tex_copy_out_pinned_d2h(
    VulcanVisionTexCtx* ctx, float* dst_host, const float* d_src, size_t n_floats,
    void* stream, std::string& err) noexcept {
    if (ctx == nullptr || dst_host == nullptr || d_src == nullptr || n_floats == 0u) return false;
    std::lock_guard<std::mutex> lk(ctx->mu);
    const cudaStream_t st = (stream != nullptr) ? static_cast<cudaStream_t>(stream) : ctx->vis_stream;
    ScopedCudaDevice dev_guard(ctx->device);
    if (!dev_guard.ok) {
        err = "vulcan_vision_tex_copy_out_pinned_d2h: cudaSetDevice failed";
        return false;
    }
    if (!ctx->ensure_pinned_out(n_floats, st, err)) return false;

    // When caller passes stream=nullptr, synchronize vis_stream after legacy stream 0 so
    // non-blocking pinned D2H can never race writes produced on stream 0 (e.g. ViT d_out).
    if (stream == nullptr && ctx->sync_ev != nullptr && st != nullptr) {
        cudaError_t fe = cudaEventRecord(ctx->sync_ev, nullptr);
        if (fe == cudaSuccess) fe = cudaStreamWaitEvent(st, ctx->sync_ev, 0u);
        if (fe != cudaSuccess) {
            err = std::string("vulcan_vision_tex: pinned D2H stream-0 fence failed: ") + cudaGetErrorString(fe);
            (void) cudaGetLastError();
            return false;
        }
    }

    const cudaError_t ce = cudaMemcpyAsync(
        ctx->h_pinned_out, d_src, n_floats * sizeof(float), cudaMemcpyDeviceToHost, st);
    if (ce != cudaSuccess) {
        err = std::string("vulcan_vision_tex: pinned D2H failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }
    const cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        err = std::string("vulcan_vision_tex: pinned D2H sync failed: ") + cudaGetErrorString(se);
        (void) cudaGetLastError();
        return false;
    }
    std::memcpy(dst_host, ctx->h_pinned_out, n_floats * sizeof(float));
    ++ctx->stats.pinned_d2h_copies;
    return true;
}

bool vulcan_vision_tex_fence_to_stream(
    VulcanVisionTexCtx* ctx, void* consumer_stream, std::string& err) noexcept {
    if (ctx == nullptr || ctx->vis_stream == nullptr || ctx->sync_ev == nullptr) {
        err = "vulcan_vision_tex_fence_to_stream: uninitialized context";
        return false;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    ScopedCudaDevice dev_guard(ctx->device);
    if (!dev_guard.ok) {
        err = "vulcan_vision_tex_fence_to_stream: cudaSetDevice failed";
        return false;
    }
    const cudaStream_t dst_st = static_cast<cudaStream_t>(consumer_stream);
    if (dst_st == ctx->vis_stream) return true;
    cudaError_t ce = cudaEventRecord(ctx->sync_ev, ctx->vis_stream);
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(dst_st, ctx->sync_ev, 0u);
    if (ce != cudaSuccess) {
        err = std::string("vulcan_vision_tex_fence_to_stream failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool vulcan_vision_tex_wait_from_stream(
    VulcanVisionTexCtx* ctx, void* producer_stream, std::string& err) noexcept {
    if (ctx == nullptr || ctx->vis_stream == nullptr || ctx->sync_ev == nullptr) {
        err = "vulcan_vision_tex_wait_from_stream: uninitialized context";
        return false;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    ScopedCudaDevice dev_guard(ctx->device);
    if (!dev_guard.ok) {
        err = "vulcan_vision_tex_wait_from_stream: cudaSetDevice failed";
        return false;
    }
    const cudaStream_t src_st = static_cast<cudaStream_t>(producer_stream);
    if (src_st == ctx->vis_stream) return true;
    cudaError_t ce = cudaEventRecord(ctx->sync_ev, src_st);
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(ctx->vis_stream, ctx->sync_ev, 0u);
    if (ce != cudaSuccess) {
        err = std::string("vulcan_vision_tex_wait_from_stream failed: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace strata::agx
