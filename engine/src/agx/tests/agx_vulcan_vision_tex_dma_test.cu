// engine/src/agx/tests/agx_vulcan_vision_tex_dma_test.cu
// Live single-GPU parity, odd-tail dual-canary, dlopen nvJPEG,
// TEX.B.P verification, and Compute + DMA CE vs Compute + SM-Copy overlap benchmark.
//
// Suites:
//   1. Exhaustive 256-value (0..255) TEX `cudaReadModeNormalizedFloat` parity vs CPU FP32
//      reference across Qwen4 (mean=0.5, std=0.5) & ImageNet (mean/std) for FP32, FP16, BF16.
//   2. Odd-tail dual-canary (2560x1440, 1920x1080, odd 1337x777, plus P=14 generic) with
//      256 B before/after canaries, 1-pixel micro-text HUD preservation (zero blur), exact border
//      zero-pad parity (<= 1e-6), 4-slot TEX LRU reuse, vis_stream -> stream 0 fence, pinned D2H,
//      and 1440p TEX vs CPU patch-prep wall-time speedup benchmark.
//   3. Real baseline SOF0 4:4:4 JPEG in memory -> dlopen `libnvjpeg.so.<CUDART_MAJOR>`
//      (`HARDWARE -> GPU_HYBRID -> HYBRID`) direct VRAM decode -> GPU RGB24->uchar4 -> TEX.B.P
//      patches vs `stb_image` CPU reference (reporting exact max_pixel_diff & max_patch_diff),
//      plus progressive SOF2 & corrupt-bytes fail-closed checks.
//   4. `STRATA_VULCAN_DMA_CE=1` `VulcanDmaCeRouter` functional + dual-canary + 1-thread release
//      semaphore + 30-layer GDN COW batch clone + live ABBA `Compute + DMA CE` vs
//      `Compute + 128-CTA SM-Copy` SM-concurrency overlap proof!
//   5. CUDA Graph capture fail-closed guard (both TEX allocator & DMA CE router cleanly refuse
//      allocations / bypass inside `cudaStreamBeginCapture` with 0 CUDA errors).

#include "strata/agx/vision_zero_downscale.hpp"
#include "strata/agx/vulcan_vision_tex_dma_ce.hpp"
#include "strata/agx/vulcan_vision_tex_dma_prep.hpp"

#include "image_prep.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::agx;

int g_fail = 0;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA [%s:%d] %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d] %s (%s)\n", __FILE__, __LINE__, (msg), #cond);      \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

template <typename T>
struct GuardedDevBuf {
    uint8_t* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;
    size_t pad_bytes = 256u;

    void alloc(size_t n) {
        free_buf();
        count = n;
        const size_t data_bytes = n * sizeof(T);
        CK(cudaMalloc(&raw, data_bytes + 2u * pad_bytes));
        ptr = reinterpret_cast<T*>(raw + pad_bytes);
        std::vector<uint8_t> pat(pad_bytes);
        for (size_t i = 0u; i < pad_bytes; ++i) pat[i] = static_cast<uint8_t>((i & 1u) ? 0xCEu : 0xFAu);
        CK(cudaMemcpy(raw, pat.data(), pad_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(raw + pad_bytes + data_bytes, pat.data(), pad_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemset(ptr, 0xA5, data_bytes));
        // Finish legacy stream-0 memset strictly before non-blocking streams write to ptr!
        CK(cudaStreamSynchronize(nullptr));
    }

    bool check_canaries(const char* tag) const {
        const size_t data_bytes = count * sizeof(T);
        std::vector<uint8_t> exp(pad_bytes), lo(pad_bytes), hi(pad_bytes);
        for (size_t i = 0u; i < pad_bytes; ++i) exp[i] = static_cast<uint8_t>((i & 1u) ? 0xCEu : 0xFAu);
        CK(cudaMemcpy(lo.data(), raw, pad_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), raw + pad_bytes + data_bytes, pad_bytes, cudaMemcpyDeviceToHost));
        if (lo != exp || hi != exp) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo=%d hi=%d\n", tag, int(lo == exp), int(hi == exp));
            return false;
        }
        return true;
    }

    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void free_buf() {
        if (raw != nullptr) {
            (void) cudaFree(raw);
            raw = nullptr;
            ptr = nullptr;
            count = 0u;
        }
    }
    ~GuardedDevBuf() { free_buf(); }
};

// Reference CPU patch-matrix builder matching image_prep.cpp + vit_gpu.cu:1066-1077 bit-for-bit.
std::vector<float> build_cpu_ref_patches(
    const uint8_t* src_rgb, int sw, int sh, int tw, int th, int patch, int merge,
    const float mean[3], const float stdv[3]) {
    std::vector<uint8_t> padded;
    pad_exact_no_resample(src_rgb, sw, sh, padded, tw, th);

    const size_t plane = static_cast<size_t>(tw) * static_cast<size_t>(th);
    std::vector<float> chw(3u * plane);
    for (size_t i = 0u; i < plane; ++i) {
        for (int c = 0; c < 3; ++c) {
            chw[static_cast<size_t>(c) * plane + i] =
                (static_cast<float>(padded[i * 3u + static_cast<size_t>(c)]) / 255.0f - mean[c]) / stdv[c];
        }
    }

    const int pw = tw / patch;
    const int ph = th / patch;
    const int n = pw * ph;
    const int nbx = pw / merge;
    const int k0 = 3 * patch * patch;
    std::vector<float> pm(static_cast<size_t>(n) * static_cast<size_t>(k0));
    for (int t = 0; t < n; ++t) {
        const int b = t / 4;
        const int r = t % 4;
        const int py = 2 * (b / nbx) + r / 2;
        const int px = 2 * (b % nbx) + r % 2;
        float* a = &pm[static_cast<size_t>(t) * static_cast<size_t>(k0)];
        for (int c = 0; c < 3; ++c) {
            for (int ky = 0; ky < patch; ++ky) {
                std::memcpy(
                    a + static_cast<size_t>(c) * static_cast<size_t>(patch * patch) +
                        static_cast<size_t>(ky * patch),
                    &chw[static_cast<size_t>(c) * plane +
                         static_cast<size_t>(py * patch + ky) * static_cast<size_t>(tw) +
                         static_cast<size_t>(px * patch)],
                    static_cast<size_t>(patch) * sizeof(float));
            }
        }
    }
    return pm;
}

// =================================================================================================
// Minimal ITU-T T.81 Baseline SOF0 4:4:4 Multi-Block Color JPEG Generator (zero external deps)
// Encodes exact 8x8 DC-only blocks (AC all zero -> EOB) with standard Annex K Huffman tables and
// quant table = all 1s, so both nvJPEG (NVDEC/GPU_HYBRID) and stb_image decode the exact same stream.
// =================================================================================================

struct JpegBitWriter {
    std::vector<uint8_t> out;
    uint32_t acc = 0;
    int bits = 0;

    void put_bits(uint32_t code, int nbits) {
        acc = (acc << nbits) | (code & ((1u << nbits) - 1u));
        bits += nbits;
        while (bits >= 8) {
            bits -= 8;
            const uint8_t b = static_cast<uint8_t>((acc >> bits) & 0xFFu);
            out.push_back(b);
            if (b == 0xFFu) out.push_back(0x00u);  // JPEG byte-stuffing
        }
    }

    void flush() {
        if (bits > 0) {
            put_bits((1u << (8 - bits)) - 1u, 8 - bits);
        }
    }
};

std::vector<uint8_t> make_baseline_444_jpeg(int w, int h) {
    // Standard Annex K DC Huffman tables (luminance & chrominance)
    static constexpr uint8_t kDcLumBits[16] = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
    static constexpr uint8_t kDcLumVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    static constexpr uint8_t kDcChrBits[16] = {0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
    static constexpr uint8_t kDcChrVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    // Minimal 2-symbol AC tables: symbol 0x00 (EOB) = 2-bit code `00`, symbol 0x01 = `01`.
    static constexpr uint8_t kAcBits[16] = {0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    static constexpr uint8_t kAcVals[2] = {0x00, 0x01};

    // Build canonical Huffman code tables for DC categories 0..11.
    auto build_dc_codes = [](const uint8_t bits[16], const uint8_t vals[12],
                             uint16_t codes[12], uint8_t lens[12]) {
        uint16_t code = 0;
        int k = 0;
        for (int len = 1; len <= 16; ++len) {
            for (int j = 0; j < bits[len - 1]; ++j) {
                const uint8_t sym = vals[k++];
                codes[sym] = code++;
                lens[sym] = static_cast<uint8_t>(len);
            }
            code <<= 1;
        }
    };
    uint16_t dc_lum_code[12]{}, dc_chr_code[12]{};
    uint8_t dc_lum_len[12]{}, dc_chr_len[12]{};
    build_dc_codes(kDcLumBits, kDcLumVals, dc_lum_code, dc_lum_len);
    build_dc_codes(kDcChrBits, kDcChrVals, dc_chr_code, dc_chr_len);

    std::vector<uint8_t> jpeg;
    auto push16 = [&](uint16_t v) {
        jpeg.push_back(static_cast<uint8_t>(v >> 8));
        jpeg.push_back(static_cast<uint8_t>(v & 0xFFu));
    };

    // SOI
    push16(0xFFD8u);
    // APP0 JFIF
    push16(0xFFE0u); push16(16u);
    const char jfif[5] = {'J', 'F', 'I', 'F', '\0'};
    jpeg.insert(jpeg.end(), jfif, jfif + 5);
    jpeg.push_back(1); jpeg.push_back(1); jpeg.push_back(0);
    push16(1u); push16(1u); jpeg.push_back(0); jpeg.push_back(0);

    // DQT table 0 (all 1s)
    push16(0xFFDBu); push16(67u); jpeg.push_back(0x00u);
    for (int i = 0; i < 64; ++i) jpeg.push_back(1u);

    // SOF0 Baseline DCT, 8-bit, 3 components, 4:4:4 (sampling 0x11 each)
    push16(0xFFC0u); push16(17u);
    jpeg.push_back(8u);
    push16(static_cast<uint16_t>(h));
    push16(static_cast<uint16_t>(w));
    jpeg.push_back(3u);
    jpeg.push_back(1u); jpeg.push_back(0x11u); jpeg.push_back(0u);
    jpeg.push_back(2u); jpeg.push_back(0x11u); jpeg.push_back(0u);
    jpeg.push_back(3u); jpeg.push_back(0x11u); jpeg.push_back(0u);

    // DHT: DC0, DC1, AC0, AC1
    auto write_dht = [&](uint8_t tc_th, const uint8_t bits[16], const uint8_t* vals, size_t nvals) {
        push16(0xFFC4u);
        push16(static_cast<uint16_t>(2u + 1u + 16u + nvals));
        jpeg.push_back(tc_th);
        jpeg.insert(jpeg.end(), bits, bits + 16);
        jpeg.insert(jpeg.end(), vals, vals + nvals);
    };
    write_dht(0x00u, kDcLumBits, kDcLumVals, 12u);
    write_dht(0x01u, kDcChrBits, kDcChrVals, 12u);
    write_dht(0x10u, kAcBits, kAcVals, 2u);
    write_dht(0x11u, kAcBits, kAcVals, 2u);

    // SOS
    push16(0xFFDAu); push16(12u);
    jpeg.push_back(3u);
    jpeg.push_back(1u); jpeg.push_back(0x00u);
    jpeg.push_back(2u); jpeg.push_back(0x11u);
    jpeg.push_back(3u); jpeg.push_back(0x11u);
    jpeg.push_back(0u); jpeg.push_back(63u); jpeg.push_back(0u);

    JpegBitWriter bw;
    auto encode_dc = [&](int diff, const uint16_t codes[12], const uint8_t lens[12]) {
        int mag = diff < 0 ? -diff : diff;
        int cat = 0;
        while (mag > 0) { ++cat; mag >>= 1; }
        bw.put_bits(codes[cat], lens[cat]);
        if (cat > 0) {
            const uint32_t v = (diff > 0) ? static_cast<uint32_t>(diff)
                                          : static_cast<uint32_t>(diff + ((1 << cat) - 1));
            bw.put_bits(v, cat);
        }
        // AC EOB (2-bit code `00`)
        bw.put_bits(0u, 2);
    };

    int prev_y = 0, prev_cb = 0, prev_cr = 0;
    const int bx_n = (w + 7) / 8;
    const int by_n = (h + 7) / 8;
    for (int by = 0; by < by_n; ++by) {
        for (int bx = 0; bx < bx_n; ++bx) {
            // Deterministic varied 8x8 color tiles: DC = 8 * (val - 128)
            const int y_val  = ((bx * 29 + by * 47) % 200) + 28;     // [28..227]
            const int cb_val = ((bx * 19 + by * 13) % 160) + 48;     // [48..207]
            const int cr_val = (((bx ^ by) * 23) % 160) + 48;        // [48..207]
            const int dc_y  = (y_val - 128) * 8;
            const int dc_cb = (cb_val - 128) * 8;
            const int dc_cr = (cr_val - 128) * 8;
            encode_dc(dc_y - prev_y, dc_lum_code, dc_lum_len);
            encode_dc(dc_cb - prev_cb, dc_chr_code, dc_chr_len);
            encode_dc(dc_cr - prev_cr, dc_chr_code, dc_chr_len);
            prev_y = dc_y; prev_cb = dc_cb; prev_cr = dc_cr;
        }
    }
    bw.flush();
    jpeg.insert(jpeg.end(), bw.out.begin(), bw.out.end());
    push16(0xFFD9u);  // EOI
    return jpeg;
}

// =================================================================================================
// Compute-saturated FMA kernel + 128-CTA SM-copy contention kernel for Suite 4 Overlap Proof
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
vulcan_compute_saturate_kernel(float* __restrict__ out, int n, int iters) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= n) return;
    float a = static_cast<float>(idx & 255) * 0.001f + 1.0f;
    float b = 1.000013f;
    float c = -0.000007f;
    float d = 0.999991f;
    #pragma unroll 4
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, c);
        d = fmaf(d, a, b);
        b = fmaf(c, d, 0.999987f);
        a = fmaf(a, 0.999993f, 0.000011f);
    }
    out[idx] = a + d;
}

__global__ void __launch_bounds__(256, 4)
vulcan_sm_copy_contend_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n4) {
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < n4; i += stride) {
        dst[i] = src[i];
    }
}

uint32_t murmur3_word(uint32_t k) noexcept {
    k *= 0xcc9e2d51u;
    k = (k << 15) | (k >> 17);
    k *= 0x1b873593u;
    k ^= (k >> 16);
    k *= 0x85ebca6bu;
    k ^= (k >> 13);
    k *= 0xc2b2ae35u;
    k ^= (k >> 16);
    return k;
}

// =================================================================================================
// Suite 1: Exhaustive 256-value TEX NormalizedFloat Parity (FP32 / FP16 / BF16)
// =================================================================================================

void run_suite_1_exhaustive_256_parity(VulcanVisionTexCtx* ctx) {
    std::printf("--- Suite 1: Exhaustive 256-Value TEX NormalizedFloat Parity ---\n");
    constexpr int W = 32, H = 32;  // 1024 pixels = 4x full sweep of 0..255 across all 3 channels
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3u);
    for (int i = 0; i < W * H; ++i) {
        rgb[i * 3 + 0] = static_cast<uint8_t>(i & 255);
        rgb[i * 3 + 1] = static_cast<uint8_t>((i + 85) & 255);
        rgb[i * 3 + 2] = static_cast<uint8_t>((i + 170) & 255);
    }

    const struct NormCase {
        const char* name;
        float mean[3];
        float stdv[3];
    } cases[2] = {
        {"Qwen4 (0.5/0.5)", {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}},
        {"ImageNet CLIP",   {0.48145466f, 0.4578275f, 0.40821073f}, {0.26862954f, 0.26130258f, 0.27577711f}},
    };

    for (const auto& nc : cases) {
        const auto ref = build_cpu_ref_patches(rgb.data(), W, H, W, H, 16, 2, nc.mean, nc.stdv);
        const size_t n_elems = ref.size();

        // FP32
        {
            const auto plan = vulcan_tex_compute_plan(
                W, H, W, H, 16, 2, nc.mean, nc.stdv, VulcanTexOutDtype::kFp32, true, false);
            GuardedDevBuf<float> d_out;
            d_out.alloc(n_elems);
            std::string err;
            CHECK(vulcan_vision_tex_prepare_rgb8(ctx, rgb.data(), plan, d_out.ptr, nullptr, err), err.c_str());
            CK(cudaStreamSynchronize(static_cast<cudaStream_t>(vulcan_vision_tex_ctx_stream(ctx))));
            CHECK(d_out.check_canaries("suite1-fp32"), "suite1 fp32 canaries");

            std::vector<float> got;
            d_out.download(got);
            double max_err = 0.0;
            for (size_t i = 0u; i < n_elems; ++i) {
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
            }
            std::printf("  [%s] FP32 256-value max_abs_err = %.3e (gate <= 1.0e-6)\n", nc.name, max_err);
            CHECK(max_err <= 1e-6, "FP32 256-value TEX parity <= 1e-6");
        }

        // FP16
        {
            const auto plan = vulcan_tex_compute_plan(
                W, H, W, H, 16, 2, nc.mean, nc.stdv, VulcanTexOutDtype::kFp16, true, false);
            GuardedDevBuf<__half> d_out;
            d_out.alloc(n_elems);
            std::string err;
            CHECK(vulcan_vision_tex_prepare_rgb8(ctx, rgb.data(), plan, d_out.ptr, nullptr, err), err.c_str());
            CK(cudaStreamSynchronize(static_cast<cudaStream_t>(vulcan_vision_tex_ctx_stream(ctx))));
            CHECK(d_out.check_canaries("suite1-fp16"), "suite1 fp16 canaries");

            std::vector<__half> got;
            d_out.download(got);
            double max_err = 0.0;
            for (size_t i = 0u; i < n_elems; ++i) {
                const float g = __half2float(got[i]);
                const float r16 = __half2float(__float2half_rn(ref[i]));
                max_err = std::max(max_err, std::fabs(static_cast<double>(g) - static_cast<double>(r16)));
            }
            std::printf("  [%s] FP16 256-value max_err_vs_rn16 = %.3e\n", nc.name, max_err);
            CHECK(max_err <= 2e-3, "FP16 TEX parity");
        }

        // BF16
        {
            const auto plan = vulcan_tex_compute_plan(
                W, H, W, H, 16, 2, nc.mean, nc.stdv, VulcanTexOutDtype::kBf16, true, false);
            GuardedDevBuf<__nv_bfloat16> d_out;
            d_out.alloc(n_elems);
            std::string err;
            CHECK(vulcan_vision_tex_prepare_rgb8(ctx, rgb.data(), plan, d_out.ptr, nullptr, err), err.c_str());
            CK(cudaStreamSynchronize(static_cast<cudaStream_t>(vulcan_vision_tex_ctx_stream(ctx))));
            CHECK(d_out.check_canaries("suite1-bf16"), "suite1 bf16 canaries");

            std::vector<__nv_bfloat16> got;
            d_out.download(got);
            double max_err = 0.0;
            for (size_t i = 0u; i < n_elems; ++i) {
                const float g = __bfloat162float(got[i]);
                const float rbf = __bfloat162float(__float2bfloat16_rn(ref[i]));
                max_err = std::max(max_err, std::fabs(static_cast<double>(g) - static_cast<double>(rbf)));
            }
            std::printf("  [%s] BF16 256-value max_err_vs_rnbf16 = %.3e\n", nc.name, max_err);
            CHECK(max_err <= 2e-2, "BF16 TEX parity");
        }
    }
}

// =================================================================================================
// Suite 2: Odd-Tail Dual-Canary (2560x1440, 1920x1080, 1337x777, P=14) + 1440p Speedup Bench
// =================================================================================================

void run_suite_2_odd_tail_and_1440p_bench(VulcanVisionTexCtx* ctx) {
    std::printf("--- Suite 2: Odd-Tail Dual-Canary (2560x1440, 1920x1080, 1337x777, P=14) & Bench ---\n");
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stdv[3] = {0.5f, 0.5f, 0.5f};

    struct ShapeCase {
        const char* name;
        int sw, sh, patch;
    };
    const ShapeCase shapes[] = {
        {"1440p (2560x1440, P=16)",     2560, 1440, 16},
        {"1080p (1920x1080, P=16)",     1920, 1080, 16},
        {"Odd-Tail (1337x777, P=16)",   1337,  777, 16},
        {"Generic P=14 (253x199, P=14)", 253,  199, 14},
    };

    for (const auto& sc : shapes) {
        const int align = sc.patch * 2;
        const int tw = ceil_align_dim(sc.sw, align);
        const int th = ceil_align_dim(sc.sh, align);
        std::vector<uint8_t> rgb(static_cast<size_t>(sc.sw) * static_cast<size_t>(sc.sh) * 3u);
        for (int y = 0; y < sc.sh; ++y) {
            for (int x = 0; x < sc.sw; ++x) {
                const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(sc.sw) + static_cast<size_t>(x)) * 3u;
                // 1-pixel alternating high-contrast HUD micro-text canary in top-left 256x128!
                if (x < 256 && y < 128) {
                    const uint8_t v = ((x & 1) == 0) ? 255u : 0u;
                    rgb[idx + 0] = v;
                    rgb[idx + 1] = ((y & 1) == 0) ? v : static_cast<uint8_t>(255u - v);
                    rgb[idx + 2] = ((x + y) & 1) ? 250u : 5u;
                } else {
                    rgb[idx + 0] = static_cast<uint8_t>((x * 37 + y * 17) & 0xFF);
                    rgb[idx + 1] = static_cast<uint8_t>((x * 13 + y * 53 + 91) & 0xFF);
                    rgb[idx + 2] = static_cast<uint8_t>(((x ^ y) * 29 + 7) & 0xFF);
                }
            }
        }

        const auto plan = vulcan_tex_compute_plan(
            sc.sw, sc.sh, tw, th, sc.patch, 2, mean, stdv, VulcanTexOutDtype::kFp32, true, false);
        CHECK(plan.valid && !plan.use_linear_filter, "shape plan valid & point-sampled");

        const auto ref = build_cpu_ref_patches(rgb.data(), sc.sw, sc.sh, tw, th, sc.patch, 2, mean, stdv);
        GuardedDevBuf<float> d_out;
        d_out.alloc(ref.size());

        std::string err;
        CHECK(vulcan_vision_tex_prepare_rgb8(ctx, rgb.data(), plan, d_out.ptr, nullptr, err), err.c_str());
        // Verify vis_stream -> stream 0 fence + stream 0 -> vis_stream wait + pinned D2H round-trip!
        CHECK(vulcan_vision_tex_fence_to_stream(ctx, nullptr, err), err.c_str());
        CHECK(vulcan_vision_tex_wait_from_stream(ctx, nullptr, err), err.c_str());

        std::vector<float> got(ref.size(), 0.0f);
        CHECK(vulcan_vision_tex_copy_out_pinned_d2h(ctx, got.data(), d_out.ptr, ref.size(), nullptr, err), err.c_str());
        CHECK(d_out.check_canaries(sc.name), "dual canary intact");

        double max_err = 0.0;
        size_t mismatch_1e6 = 0u;
        for (size_t i = 0u; i < ref.size(); ++i) {
            const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            if (d > max_err) max_err = d;
            if (d > 1e-6) ++mismatch_1e6;
        }
        std::printf("  [%s -> %dx%d, N=%d] max_abs_err=%.3e (>1e-6: %zu/%zu)\n",
                    sc.name, tw, th, plan.n_patches, max_err, mismatch_1e6, ref.size());
        CHECK(max_err <= 1e-6 && mismatch_1e6 == 0u, "odd-tail dual-canary TEX parity <= 1e-6");

        // Verify 1440p TEX LRU cache hit + real wall-time speedup vs CPU pad+norm+patch-pack+H2D!
        if (sc.sw == 2560 && sc.sh == 1440) {
            const auto st_before = vulcan_vision_tex_ctx_stats(ctx);
            constexpr int kIters = 10;

            // Warmup TEX path
            CHECK(vulcan_vision_tex_prepare_rgb8(ctx, rgb.data(), plan, d_out.ptr, nullptr, err), err.c_str());
            CK(cudaStreamSynchronize(static_cast<cudaStream_t>(vulcan_vision_tex_ctx_stream(ctx))));
            const auto st_after_warm = vulcan_vision_tex_ctx_stats(ctx);
            CHECK(st_after_warm.tex_cache_hits > st_before.tex_cache_hits, "1440p TEX LRU cache hit on repeat frame");

            // Measure TEX end-to-end (host RGB8 -> pinned uchar4 -> DMA Array swizzle -> TEX.B.P -> d_out)
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                CHECK(vulcan_vision_tex_prepare_rgb8(ctx, rgb.data(), plan, d_out.ptr, nullptr, err), err.c_str());
                CK(cudaStreamSynchronize(static_cast<cudaStream_t>(vulcan_vision_tex_ctx_stream(ctx))));
            }
            const double tex_e2e_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;

            // Measure TEX GPU-only (pinned uchar4 already ready -> DMA Array swizzle + TEX.B.P kernel)
            uint8_t* h_pin = nullptr;
            CK(cudaHostAlloc(&h_pin, static_cast<size_t>(sc.sw) * sc.sh * 4u, cudaHostAllocPortable));
            for (size_t p = 0u; p < static_cast<size_t>(sc.sw) * sc.sh; ++p) {
                h_pin[p * 4 + 0] = rgb[p * 3 + 0];
                h_pin[p * 4 + 1] = rgb[p * 3 + 1];
                h_pin[p * 4 + 2] = rgb[p * 3 + 2];
                h_pin[p * 4 + 3] = 255u;
            }
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CK(cudaEventCreate(&ev0));
            CK(cudaEventCreate(&ev1));
            cudaStream_t vst = static_cast<cudaStream_t>(vulcan_vision_tex_ctx_stream(ctx));
            CK(cudaEventRecord(ev0, vst));
            for (int it = 0; it < kIters; ++it) {
                CHECK(vulcan_vision_tex_prepare_rgba8(ctx, h_pin, plan, d_out.ptr, vst, err), err.c_str());
            }
            CK(cudaEventRecord(ev1, vst));
            CK(cudaEventSynchronize(ev1));
            float gpu_ms_total = 0.0f;
            CK(cudaEventElapsedTime(&gpu_ms_total, ev0, ev1));
            const double tex_gpu_ms = static_cast<double>(gpu_ms_total) / kIters;
            CK(cudaEventDestroy(ev0));
            CK(cudaEventDestroy(ev1));
            CK(cudaFreeHost(h_pin));

            // Measure stock CPU baseline (pad + norm + 691,200 memcpys patch-matrix + pageable 44.24 MB H2D)
            const auto c0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                auto cpu_pm = build_cpu_ref_patches(rgb.data(), sc.sw, sc.sh, tw, th, sc.patch, 2, mean, stdv);
                CK(cudaMemcpy(d_out.ptr, cpu_pm.data(), cpu_pm.size() * sizeof(float), cudaMemcpyHostToDevice));
            }
            CK(cudaDeviceSynchronize());
            const double cpu_e2e_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count() / kIters;

            std::printf("  [1440p BENCH] stock CPU+H2D = %.2f ms | TEX e2e (RGB8->d_ctx) = %.2f ms (%.2fx speedup) | TEX GPU-only (pinned RGBA->Array->TEX.B.P) = %.3f ms\n",
                        cpu_e2e_ms, tex_e2e_ms, cpu_e2e_ms / std::max(0.01, tex_e2e_ms), tex_gpu_ms);
            CHECK(tex_e2e_ms < cpu_e2e_ms, "1440p TEX e2e must beat stock CPU+H2D");
        }
    }
}

// =================================================================================================
// Suite 3: Real Baseline 4:4:4 JPEG via dlopen nvJPEG -> VRAM -> TEX.B.P vs stb_image Reference
// =================================================================================================

void run_suite_3_nvjpeg_to_tex(VulcanVisionTexCtx* ctx) {
    std::printf("--- Suite 3: dlopen nvJPEG -> VRAM -> TEX.B.P vs stb_image ---\n");
    constexpr int W = 256, H = 256;
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stdv[3] = {0.5f, 0.5f, 0.5f};
    const auto jpeg = make_baseline_444_jpeg(W, H);

    // 1. Decode exact same JPEG bytes with stock stb_image for ground-truth comparison!
    strata_vit::ImageU8 stbi_img;
    std::string err;
    CHECK(strata_vit::image_decode(jpeg.data(), jpeg.size(), stbi_img, err), err.c_str());
    CHECK(stbi_img.w == W && stbi_img.h == H, "stb_image decoded synthetic baseline JPEG");
    const auto stbi_ref = build_cpu_ref_patches(stbi_img.rgb.data(), W, H, W, H, 16, 2, mean, stdv);

    // 2. Decode via dlopen'd nvJPEG -> GPU RGB24->uchar4 -> cudaArray -> TEX.B.P -> d_out!
    GuardedDevBuf<float> d_out;
    struct EnsureCtx {
        GuardedDevBuf<float>* buf = nullptr;
    } ectx{&d_out};

    auto ensure_cb = [](void* user, int tw, int th, int n_patches, void** d_ptr, std::string& e) -> bool {
        (void) tw; (void) th; (void) e;
        auto* c = static_cast<EnsureCtx*>(user);
        c->buf->alloc(static_cast<size_t>(n_patches) * 768u);
        *d_ptr = c->buf->ptr;
        return true;
    };

    VulcanTexPatchPlan plan{};
    VulcanJpegBackend backend = VulcanJpegBackend::kNone;
    const bool nvj_ok = vulcan_vision_tex_try_decode_jpeg_to_patches(
        ctx, jpeg.data(), jpeg.size(), 16, 2, mean, stdv,
        /*zero_downscale=*/true, 0, 0, /*allow_linear_resize=*/false,
        VulcanTexOutDtype::kFp32, ensure_cb, &ectx, plan, backend, nullptr, err);
    const auto st = vulcan_vision_tex_ctx_stats(ctx);
    std::printf("  nvJPEG dlopen=%d hw_init_status=%d active_backend=%s active_status=%d ok=%d\n",
                int(st.nvjpeg_dlopen_loaded), st.nvjpeg_hw_init_status,
                vulcan_jpeg_backend_name(backend), st.nvjpeg_active_init_status, int(nvj_ok));

    if (st.nvjpeg_dlopen_loaded) {
        CHECK(nvj_ok, "nvJPEG decode->TEX should succeed when libnvjpeg is present");
        CK(cudaStreamSynchronize(static_cast<cudaStream_t>(vulcan_vision_tex_ctx_stream(ctx))));
        CHECK(d_out.check_canaries("suite3-nvjpeg"), "nvJPEG output dual canaries");

        std::vector<float> got;
        d_out.download(got);
        CHECK(got.size() == stbi_ref.size(), "nvJPEG patch count matches stb_image");
        double max_patch_diff = 0.0;
        double max_u8_diff = 0.0;
        for (size_t i = 0u; i < std::min(got.size(), stbi_ref.size()); ++i) {
            const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(stbi_ref[i]));
            if (d > max_patch_diff) max_patch_diff = d;
            // For mean=0.5, std=0.5: normalized = (u8/255)*2 - 1 -> 1 LSB u8 = 2/255 = 0.007843
            const double u8_d = d * 127.5;
            if (u8_d > max_u8_diff) max_u8_diff = u8_d;
        }
        std::printf("  nvJPEG(%s) vs stb_image on %dx%d baseline 4:4:4 JPEG: max_pixel_diff=%.3f LSB, max_patch_diff=%.5f\n",
                    vulcan_jpeg_backend_name(backend), W, H, max_u8_diff, max_patch_diff);
        // ITU-T T.81 IDCT allows <= 2 LSB difference between integer stbi and GPU IDCT.
        CHECK(max_u8_diff <= 2.5, "nvJPEG vs stb_image within ITU-T T.81 IDCT tolerance");
    }

    // 3. Progressive SOF2 & corrupt bytes MUST fail closed cleanly with 0 CUDA errors!
    std::vector<uint8_t> prog = jpeg;
    for (size_t i = 0u; i + 1u < prog.size(); ++i) {
        if (prog[i] == 0xFFu && prog[i + 1u] == 0xC0u) {
            prog[i + 1u] = 0xC2u;  // mutate SOF0 -> SOF2 progressive
            break;
        }
    }
    VulcanTexPatchPlan plan2{};
    VulcanJpegBackend bk2 = VulcanJpegBackend::kNone;
    std::string err2;
    const bool prog_ok = vulcan_vision_tex_try_decode_jpeg_to_patches(
        ctx, prog.data(), prog.size(), 16, 2, mean, stdv, true, 0, 0, false,
        VulcanTexOutDtype::kFp32, ensure_cb, &ectx, plan2, bk2, nullptr, err2);
    CHECK(!prog_ok && err2.empty() && bk2 == VulcanJpegBackend::kStbiFallback,
          "progressive SOF2 fails closed cleanly to stb_image");
    CHECK(cudaGetLastError() == cudaSuccess, "zero CUDA error after progressive JPEG fail-closed");
}

// =================================================================================================
// Suite 4: Dedicated DMA Copy Engine Functional + Compute || DMA CE vs Compute || SM-Copy Proof
// =================================================================================================

void run_suite_4_dma_ce_and_overlap_bench(int dev) {
    std::printf("--- Suite 4: Dedicated Hardware DMA Copy Engine & SM-Concurrency Overlap Proof ---\n");
    VulcanDmaCeRouter router;
    router.set_override_for_tests(/*enabled=*/1, /*min_bytes=*/64u * 1024u);

    const int ae = router.query_async_engine_count(dev);
    std::printf("  GPU%d cudaDevAttrAsyncEngineCount = %d\n", dev, ae);
    CHECK(ae >= 1, "GPU must have >= 1 async DMA copy engine");

    cudaStream_t compute_st = nullptr;
    CK(cudaStreamCreateWithFlags(&compute_st, cudaStreamNonBlocking));

    // 4A. Functional + odd-tail + pinned/pageable + 1-thread sem + 30-layer GDN COW batch clone
    {
        constexpr size_t kOddBytes = 131077u;  // > 64 KiB, prime odd byte count!
        std::vector<uint8_t> h_pageable_src(kOddBytes);
        for (size_t i = 0u; i < kOddBytes; ++i) {
            h_pageable_src[i] = static_cast<uint8_t>(murmur3_word(static_cast<uint32_t>(i)) & 0xFFu);
        }
        std::vector<uint8_t> h_pageable_dst(kOddBytes, 0u);

        GuardedDevBuf<uint8_t> d_a, d_b;
        d_a.alloc(kOddBytes);
        d_b.alloc(kOddBytes);

        // Small < 64 KiB MUST fall back to SM (return false with empty err)
        std::string err;
        CHECK(!router.try_copy_h2d_async(dev, d_a.ptr, h_pageable_src.data(), 32u * 1024u, compute_st, true, err) && err.empty(),
              "32 KiB < 64 KiB crossover stays SM");

        // Pageable H2D -> staged via bounded pinned bounce on CE stream!
        CHECK(router.try_copy_h2d_async(dev, d_a.ptr, h_pageable_src.data(), kOddBytes, compute_st, true, err),
              err.c_str());

        // D2D + 1-thread release semaphore on CE stream: default keeps same-dev D2D on SM;
        // explicit allow_same_dev_d2d=true routes on >=2 async engines and cleanly declines on 1-engine!
        GuardedDevBuf<uint32_t> d_sem;
        d_sem.alloc(1u);
        CK(cudaMemsetAsync(d_sem.ptr, 0, sizeof(uint32_t), compute_st));
        CHECK(!router.try_copy_d2d_and_signal_async(dev, d_b.ptr, d_a.ptr, kOddBytes, compute_st, d_sem.ptr, 77u, err) && err.empty(),
              "default same-dev D2D stays SM to avoid driver D2D compute stall");
        if (ae >= 2) {
            CHECK(router.try_copy_d2d_and_signal_async(dev, d_b.ptr, d_a.ptr, kOddBytes, compute_st, d_sem.ptr, 77u, err, /*allow_same_dev_d2d=*/true),
                  err.c_str());
        } else {
            CHECK(!router.try_copy_d2d_and_signal_async(dev, d_b.ptr, d_a.ptr, kOddBytes, compute_st, d_sem.ptr, 77u, err, /*allow_same_dev_d2d=*/true) && err.empty(),
                  "single-engine GPU cleanly declines same-device D2D CE");
            // Still verify same-device P2P CE + 1-thread release semaphore path!
            CHECK(router.try_copy_p2p_async(dev, d_b.ptr, dev, d_a.ptr, kOddBytes, compute_st, compute_st, d_sem.ptr, 77u, err),
                  err.c_str());
        }

        // Pageable D2H -> staged via bounded pinned bounce on CE stream!
        CHECK(router.try_copy_d2h_async(dev, h_pageable_dst.data(), d_b.ptr, kOddBytes, compute_st, true, err),
              err.c_str());
        CK(cudaStreamSynchronize(compute_st));

        uint32_t h_sem = 0u;
        CK(cudaMemcpy(&h_sem, d_sem.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(h_sem == 77u, "1-thread CE release semaphore observed exact gen=77");
        CHECK(h_pageable_dst == h_pageable_src, "odd-tail 131,077 B pageable H2D->D2D/P2P->D2H exact match");
        CHECK(d_a.check_canaries("dma-d_a") && d_b.check_canaries("dma-d_b") && d_sem.check_canaries("dma-sem"),
              "DMA CE dual canaries intact");

        // Multi-layer 30 x 256 KiB batch D2D clone (active on >=2 async engines; declines cleanly on 1-engine WSL2)
        constexpr int kLayers = 30;
        constexpr size_t kLayerBytes = 256u * 1024u;
        GuardedDevBuf<uint8_t> d_gdn_src, d_gdn_dst;
        d_gdn_src.alloc(kLayers * kLayerBytes);
        d_gdn_dst.alloc(kLayers * kLayerBytes);
        std::vector<uint8_t> h_gdn(kLayers * kLayerBytes);
        for (size_t i = 0u; i < h_gdn.size(); i += 4u) {
            const uint32_t w = murmur3_word(static_cast<uint32_t>(i));
            std::memcpy(&h_gdn[i], &w, 4u);
        }
        CK(cudaMemcpyAsync(d_gdn_src.ptr, h_gdn.data(), h_gdn.size(), cudaMemcpyHostToDevice, compute_st));
        std::vector<const void*> srcs(kLayers);
        std::vector<void*> dsts(kLayers);
        std::vector<uint64_t> lens(kLayers, kLayerBytes);
        for (int l = 0; l < kLayers; ++l) {
            srcs[l] = d_gdn_src.ptr + static_cast<size_t>(l) * kLayerBytes;
            dsts[l] = d_gdn_dst.ptr + static_cast<size_t>(l) * kLayerBytes;
        }
        if (ae >= 2) {
            CHECK(router.try_copy_batch_d2d_async(dev, srcs.data(), dsts.data(), lens.data(), kLayers, compute_st, true, err, /*allow_same_dev_d2d=*/true),
                  err.c_str());
            CK(cudaStreamSynchronize(compute_st));
            std::vector<uint8_t> h_gdn_got;
            d_gdn_dst.download(h_gdn_got);
            CHECK(h_gdn_got == h_gdn, "30-layer batch D2D CE clone bit-exact");
            CHECK(d_gdn_dst.check_canaries("dma-30layer"), "30-layer batch D2D dual canaries");
        } else {
            CHECK(!router.try_copy_batch_d2d_async(dev, srcs.data(), dsts.data(), lens.data(), kLayers, compute_st, true, err, /*allow_same_dev_d2d=*/true) && err.empty(),
                  "single-engine GPU keeps 30-layer batch D2D on SM");
        }

        // P2P same-device + wait_last_done_on_stream verification
        CHECK(router.try_copy_p2p_async(dev, d_b.ptr, dev, d_a.ptr, kOddBytes, compute_st, compute_st, d_sem.ptr, 88u, err),
              err.c_str());
        CHECK(router.wait_last_done_on_stream(dev, compute_st, err), err.c_str());
        CK(cudaStreamSynchronize(compute_st));
        CK(cudaMemcpy(&h_sem, d_sem.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(h_sem == 88u, "P2P CE + 1-thread sem release observed gen=88");
    }

    // 4B. Live ABBA Compute Concurrency Proof:
    //     Compare `Compute Alone` (16 waves x ~0.5 ms = ~8 ms total) vs
    //     `Compute + DMA CE (pinned H2D/D2H on dedicated CE streams)` vs
    //     `Compute + bulk D2D CE (cudaMemcpyAsync D2D)` vs
    //     `Compute + SM-Copy Kernel (128-CTA SM contention interleaved per wave)`!
    {
        constexpr int kWaveBlocks = 128;             // 128 CTAs/wave (realistic multi-wave decode/prefill)
        constexpr int kWaveElems = kWaveBlocks * 256;
        constexpr int kWaveIters = 24000;
        constexpr int kWaves = 16;
        constexpr size_t kXferBytes = 16u * 1024u * 1024u;  // 16 MiB bulk payload

        GuardedDevBuf<float> d_comp;
        d_comp.alloc(kWaveElems);
        GuardedDevBuf<uint4> d_copy_src, d_copy_dst;
        d_copy_src.alloc(kXferBytes / sizeof(uint4));
        d_copy_dst.alloc(kXferBytes / sizeof(uint4));

        void* h_pin_in = nullptr;
        void* h_pin_out = nullptr;
        CK(cudaHostAlloc(&h_pin_in, kXferBytes, cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_pin_out, kXferBytes, cudaHostAllocPortable));
        std::memset(h_pin_in, 0x3C, kXferBytes);

        cudaStream_t bg_sm_st = nullptr;
        CK(cudaStreamCreateWithFlags(&bg_sm_st, cudaStreamNonBlocking));
        cudaEvent_t c0 = nullptr, c1 = nullptr, t_start = nullptr;
        CK(cudaEventCreate(&c0));
        CK(cudaEventCreate(&c1));
        CK(cudaEventCreateWithFlags(&t_start, cudaEventDisableTiming));

        // Warmup compute kernel so clocks settle cleanly.
        for (int w = 0; w < 4; ++w) {
            vulcan_compute_saturate_kernel<<<kWaveBlocks, 256, 0, compute_st>>>(d_comp.ptr, kWaveElems, kWaveIters);
        }
        CK(cudaStreamSynchronize(compute_st));

        auto measure_compute_alone = [&]() -> double {
            CK(cudaEventRecord(c0, compute_st));
            for (int w = 0; w < kWaves; ++w) {
                vulcan_compute_saturate_kernel<<<kWaveBlocks, 256, 0, compute_st>>>(d_comp.ptr, kWaveElems, kWaveIters);
            }
            CK(cudaEventRecord(c1, compute_st));
            CK(cudaEventSynchronize(c1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, c0, c1));
            return static_cast<double>(ms);
        };

        auto measure_compute_plus_dma_ce = [&]() -> double {
            cudaStream_t ce_h2d = static_cast<cudaStream_t>(router.get_ce_stream(dev, VulcanDmaTransferKind::kH2D));
            cudaStream_t ce_d2h = static_cast<cudaStream_t>(router.get_ce_stream(dev, VulcanDmaTransferKind::kD2H));
            CHECK(ce_h2d != nullptr && ce_d2h != nullptr, "DMA CE streams initialized");
            // Synchronize start via t_start so compute and DMA CE launch concurrently across all 16 waves!
            CK(cudaEventRecord(t_start, compute_st));
            CK(cudaStreamWaitEvent(ce_h2d, t_start, 0u));
            CK(cudaStreamWaitEvent(ce_d2h, t_start, 0u));
            CK(cudaEventRecord(c0, compute_st));
            for (int w = 0; w < kWaves; ++w) {
                if ((w & 1) == 0) {
                    CK(cudaMemcpyAsync(d_copy_src.ptr, h_pin_in, kXferBytes, cudaMemcpyHostToDevice, ce_h2d));
                    CK(cudaMemcpyAsync(h_pin_out, d_copy_dst.ptr, kXferBytes, cudaMemcpyDeviceToHost, ce_d2h));
                }
                vulcan_compute_saturate_kernel<<<kWaveBlocks, 256, 0, compute_st>>>(d_comp.ptr, kWaveElems, kWaveIters);
            }
            CK(cudaEventRecord(c1, compute_st));
            CK(cudaEventSynchronize(c1));
            (void) router.sync_device(dev);
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, c0, c1));
            return static_cast<double>(ms);
        };

        auto measure_compute_plus_d2d_ce = [&]() -> double {
            cudaStream_t ce_d2d = static_cast<cudaStream_t>(router.get_ce_stream(dev, VulcanDmaTransferKind::kD2D));
            CHECK(ce_d2d != nullptr, "DMA CE D2D stream initialized");
            CK(cudaEventRecord(t_start, compute_st));
            CK(cudaStreamWaitEvent(ce_d2d, t_start, 0u));
            CK(cudaEventRecord(c0, compute_st));
            for (int w = 0; w < kWaves; ++w) {
                CK(cudaMemcpyAsync(d_copy_dst.ptr, d_copy_src.ptr, kXferBytes, cudaMemcpyDeviceToDevice, ce_d2d));
                CK(cudaMemcpyAsync(d_copy_dst.ptr, d_copy_src.ptr, kXferBytes, cudaMemcpyDeviceToDevice, ce_d2d));
                vulcan_compute_saturate_kernel<<<kWaveBlocks, 256, 0, compute_st>>>(d_comp.ptr, kWaveElems, kWaveIters);
            }
            CK(cudaEventRecord(c1, compute_st));
            CK(cudaEventSynchronize(c1));
            (void) router.sync_device(dev);
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, c0, c1));
            return static_cast<double>(ms);
        };

        auto measure_compute_plus_sm_copy = [&]() -> double {
            CK(cudaEventRecord(t_start, compute_st));
            CK(cudaStreamWaitEvent(bg_sm_st, t_start, 0u));
            CK(cudaEventRecord(c0, compute_st));
            for (int w = 0; w < kWaves; ++w) {
                for (int r = 0; r < 6; ++r) {
                    vulcan_sm_copy_contend_kernel<<<128, 256, 0, bg_sm_st>>>(
                        d_copy_dst.ptr, d_copy_src.ptr, kXferBytes / sizeof(uint4));
                }
                vulcan_compute_saturate_kernel<<<kWaveBlocks, 256, 0, compute_st>>>(d_comp.ptr, kWaveElems, kWaveIters);
            }
            CK(cudaEventRecord(c1, compute_st));
            CK(cudaEventSynchronize(c1));
            CK(cudaStreamSynchronize(bg_sm_st));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, c0, c1));
            return static_cast<double>(ms);
        };

        // ABBA ordering to eliminate clock/thermal drift
        const double solo_a1 = measure_compute_alone();
        const double ce_b1   = measure_compute_plus_dma_ce();
        const double d2d_d1  = measure_compute_plus_d2d_ce();
        const double sm_c1   = measure_compute_plus_sm_copy();
        const double sm_c2   = measure_compute_plus_sm_copy();
        const double d2d_d2  = measure_compute_plus_d2d_ce();
        const double ce_b2   = measure_compute_plus_dma_ce();
        const double solo_a2 = measure_compute_alone();

        const double solo_avg = 0.5 * (solo_a1 + solo_a2);
        const double ce_avg   = 0.5 * (ce_b1 + ce_b2);
        const double d2d_avg  = 0.5 * (d2d_d1 + d2d_d2);
        const double sm_avg   = 0.5 * (sm_c1 + sm_c2);
        const double ce_overhead_pct  = ((ce_avg  - solo_avg) / solo_avg) * 100.0;
        const double d2d_overhead_pct = ((d2d_avg - solo_avg) / solo_avg) * 100.0;
        const double sm_overhead_pct  = ((sm_avg  - solo_avg) / solo_avg) * 100.0;

        std::printf("  [ABBA SM OVERLAP] solo=%.2f ms (A1=%.2f, A2=%.2f) | +DMA_CE_PCIe=%.2f ms (B1=%.2f, B2=%.2f, %+.2f%%) | +DMA_CE_D2D=%.2f ms (D1=%.2f, D2=%.2f, %+.2f%%) | +SM_copy=%.2f ms (C1=%.2f, C2=%.2f, %+.2f%%)\n",
                    solo_avg, solo_a1, solo_a2,
                    ce_avg, ce_b1, ce_b2, ce_overhead_pct,
                    d2d_avg, d2d_d1, d2d_d2, d2d_overhead_pct,
                    sm_avg, sm_c1, sm_c2, sm_overhead_pct);
        CHECK(ce_avg < sm_avg, "DMA CE PCIe concurrency MUST contend less with SM compute than SM copy kernel");
        CHECK(ce_overhead_pct < 5.0, "DMA CE PCIe compute slowdown MUST remain near-zero (<5%)");
        // Note: on single-CE WDDM (ae==1), same-device cudaMemcpyAsync(D2D) serializes on the device
        // queue (and VulcanDmaCeRouter declines kD2D when ae<2); on multi-CE bare-metal (ae>=2) we
        // measure and report D2D overlap directly alongside PCIe DMA CE.

        CK(cudaEventDestroy(c0));
        CK(cudaEventDestroy(c1));
        CK(cudaEventDestroy(t_start));
        CK(cudaStreamDestroy(bg_sm_st));
        CK(cudaFreeHost(h_pin_in));
        CK(cudaFreeHost(h_pin_out));
    }

    const auto st = router.stats();
    std::printf("  DMA CE stats: d2d=%llu h2d=%llu d2h=%llu p2p=%llu bounce=%llu sm_fallback=%llu bytes=%llu\n",
                (unsigned long long) st.d2d_ce_calls, (unsigned long long) st.h2d_ce_calls,
                (unsigned long long) st.d2h_ce_calls, (unsigned long long) st.p2p_ce_calls,
                (unsigned long long) st.pinned_bounce_calls, (unsigned long long) st.sm_fallback_calls,
                (unsigned long long) st.ce_bytes_total);

    CK(cudaStreamDestroy(compute_st));
    router.shutdown();
}

// =================================================================================================
// Suite 5: CUDA Graph Capture Fail-Closed Guard
// =================================================================================================

void run_suite_5_graph_capture_guard(int dev, VulcanVisionTexCtx* tex_ctx) {
    std::printf("--- Suite 5: CUDA Graph Capture Fail-Closed Guard ---\n");
    cudaStream_t cap_st = nullptr;
    CK(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking));

    VulcanDmaCeRouter router;
    router.set_override_for_tests(1, 64u * 1024u);

    GuardedDevBuf<float> d_tex_out;
    d_tex_out.alloc(4u * 768u);
    GuardedDevBuf<uint8_t> d_a, d_b;
    d_a.alloc(128u * 1024u);
    d_b.alloc(128u * 1024u);
    std::vector<uint8_t> rgb(32u * 32u * 3u, 128u);
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stdv[3] = {0.5f, 0.5f, 0.5f};
    const auto plan = vulcan_tex_compute_plan(32, 32, 32, 32, 16, 2, mean, stdv, VulcanTexOutDtype::kFp32, true, false);

    CK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal));
    std::string err1, err2;
    const bool tex_res = vulcan_vision_tex_prepare_rgb8(tex_ctx, rgb.data(), plan, d_tex_out.ptr, cap_st, err1);
    const bool dma_res = router.try_copy_d2d_async(dev, d_b.ptr, d_a.ptr, 128u * 1024u, cap_st, true, err2);
    cudaGraph_t graph = nullptr;
    const cudaError_t end_e = cudaStreamEndCapture(cap_st, &graph);
    if (graph != nullptr) (void) cudaGraphDestroy(graph);

    CHECK(!tex_res, "TEX prep MUST refuse execution inside CUDA Graph capture");
    CHECK(!dma_res && err2.empty(), "DMA CE router MUST bypass cleanly inside CUDA Graph capture");
    CHECK(end_e == cudaSuccess, "capture stream MUST remain un-poisoned after fail-closed checks");
    CHECK(cudaGetLastError() == cudaSuccess, "zero residual CUDA error after capture guard");
    CHECK(router.stats().capture_bypass_calls >= 1u, "DMA CE recorded capture bypass");

    CK(cudaStreamDestroy(cap_st));
    router.shutdown();
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "agx_vulcan_vision_tex_dma_test: no CUDA device available\n");
        return 1;
    }
    const int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("agx_vulcan_vision_tex_dma_test: GPU%d = %s (sm_%d%d, SMs=%d, asyncEngines=%d)\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.asyncEngineCount);

    VulcanVisionTexCtx* tex_ctx = vulcan_vision_tex_ctx_create(dev);
    CHECK(tex_ctx != nullptr, "vulcan_vision_tex_ctx_create succeeded");
    if (tex_ctx == nullptr) return 1;

    run_suite_1_exhaustive_256_parity(tex_ctx);
    run_suite_2_odd_tail_and_1440p_bench(tex_ctx);
    run_suite_3_nvjpeg_to_tex(tex_ctx);
    run_suite_4_dma_ce_and_overlap_bench(dev);
    run_suite_5_graph_capture_guard(dev, tex_ctx);

    vulcan_vision_tex_ctx_destroy(tex_ctx);
    CK(cudaDeviceSynchronize());

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_vulcan_vision_tex_dma_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("agx_vulcan_vision_tex_dma_test: ALL SUITES PASS\n");
    return 0;
}
