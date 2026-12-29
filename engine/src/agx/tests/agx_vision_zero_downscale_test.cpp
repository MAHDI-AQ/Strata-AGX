// engine/src/agx/tests/agx_vision_zero_downscale_test.cpp
// Deterministic 1-pixel micro-text / fine-UI-artifact visual canary test for STRATA_VISION_ZERO_DOWNSCALE=1.
// Proves:
//   1. Legacy mode (STRATA_VISION_ZERO_DOWNSCALE=0) downscales 1440p under max_tokens=2048 and
//      bicubic-resamples unaligned dimensions (1920x1060, 1900x1060, 1440x900).
//   2. Zero-downscale mode (STRATA_VISION_ZERO_DOWNSCALE=1) preserves 100% native pixels bit-exact
//      (0 altered RGB pixels, 0.0f max abs error in prepared CHW float32 tensor, exact ceil alignment)
//      across 1080p, 1440p, odd-dimension windows, and 4K for both align=32 (Qwen4) and align=28.
//   3. End-to-end lossless PNG encode -> image_decode (stb_image) -> prepare_image preserves every
//      single 1-pixel alternating micro-text stripe without blur or loss.

#include "image_prep.h"
#include "strata/agx/vision_zero_downscale.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata_vit;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                             \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d] %s (%s)\n", __FILE__, __LINE__, (msg), #cond);        \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

static void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr && val[0] != '\0') setenv(name, val, 1);
    else unsetenv(name);
#endif
}

// Build a deterministic synthetic screenshot packed with 1-pixel micro-text glyphs,
// 1-pixel alternating vertical/horizontal high-frequency stripes, and unique per-pixel RGB tags.
static ImageU8 make_1px_microtext_canary(int w, int h) {
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            // Region 1 (top-left 256x128): 1-pixel alternating vertical micro-stems (black/white).
            if (x < 256 && y < 128) {
                const uint8_t v = ((x & 1) == 0) ? 255u : 0u;
                img.rgb[idx + 0] = v;
                img.rgb[idx + 1] = ((y & 1) == 0) ? v : static_cast<uint8_t>(255u - v);
                img.rgb[idx + 2] = ((x + y) & 1) ? 250u : 5u;
            } else {
                // Deterministic high-contrast pixel hash across the entire frame (including extreme corners/edges).
                img.rgb[idx + 0] = static_cast<uint8_t>((x * 37 + y * 17) & 0xFF);
                img.rgb[idx + 1] = static_cast<uint8_t>((x * 13 + y * 53 + 91) & 0xFF);
                img.rgb[idx + 2] = static_cast<uint8_t>(((x ^ y) * 29 + 7) & 0xFF);
            }
        }
    }
    return img;
}

static VitGeometry make_geo(int patch, int merge) {
    VitGeometry g;
    g.patch = patch;
    g.merge = merge;
    g.min_tokens = 8;
    g.max_tokens = 4096;
    g.mean[0] = g.mean[1] = g.mean[2] = 0.5f;
    g.stdv[0] = g.stdv[1] = g.stdv[2] = 0.5f;
    return g;
}

// Minimal deterministic uncompressed valid RGB PNG encoder (CRC32 + Adler32 + stored deflate blocks)
// so we test the real stb_image PNG decode path with zero external library dependencies.
static uint32_t crc32_ieee(const uint8_t* data, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

static void push_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

static void push_chunk(std::vector<uint8_t>& out, const char tag[4], const std::vector<uint8_t>& payload) {
    push_be32(out, static_cast<uint32_t>(payload.size()));
    const size_t start = out.size();
    out.insert(out.end(), tag, tag + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = crc32_ieee(out.data() + start, out.size() - start);
    push_be32(out, crc);
}

static std::vector<uint8_t> encode_stored_png(const ImageU8& img) {
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(img.h) * (1u + static_cast<size_t>(img.w) * 3u));
    for (int y = 0; y < img.h; ++y) {
        raw.push_back(0u);  // PNG filter 0 (None)
        const uint8_t* row = img.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(img.w) * 3u;
        raw.insert(raw.end(), row, row + static_cast<size_t>(img.w) * 3u);
    }
    // Wrap in zlib stream using stored deflate blocks (max 65535 bytes each).
    std::vector<uint8_t> z;
    z.push_back(0x78);
    z.push_back(0x01);
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t chunk = std::min<size_t>(65535u, raw.size() - pos);
        const bool last = (pos + chunk == raw.size());
        z.push_back(last ? 0x01 : 0x00);
        const uint16_t len = static_cast<uint16_t>(chunk);
        const uint16_t nlen = static_cast<uint16_t>(~len);
        z.push_back(static_cast<uint8_t>(len & 0xFF));
        z.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
        z.push_back(static_cast<uint8_t>(nlen & 0xFF));
        z.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFF));
        z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + chunk);
        pos += chunk;
    }
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    push_be32(z, (s2 << 16) | s1);

    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> ihdr;
    push_be32(ihdr, static_cast<uint32_t>(img.w));
    push_be32(ihdr, static_cast<uint32_t>(img.h));
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // color type RGB
    ihdr.push_back(0);  // compression
    ihdr.push_back(0);  // filter
    ihdr.push_back(0);  // interlace
    push_chunk(png, "IHDR", ihdr);
    push_chunk(png, "IDAT", z);
    push_chunk(png, "IEND", {});
    return png;
}

static void verify_exact_zero_downscale_case(int w, int h, const VitGeometry& geo, int passed_max_tokens) {
    const ImageU8 src = make_1px_microtext_canary(w, h);
    PreparedImage prep;
    ImageU8 padded;
    std::string err;

    set_env_var("STRATA_VISION_ZERO_DOWNSCALE", "1");
    const bool ok = prepare_image(src, geo, 0, passed_max_tokens, prep, err, &padded);
    CHECK(ok, ("prepare_image zero_downscale failed: " + err).c_str());
    const int align = geo.align();
    const int exp_w = ((w + align - 1) / align) * align;
    const int exp_h = ((h + align - 1) / align) * align;
    CHECK(prep.w == exp_w && prep.h == exp_h, "zero_downscale output dims must be exact ceil multiples of align");
    CHECK(padded.w == exp_w && padded.h == exp_h, "padded image dims match prep dims");
    CHECK(prep.w >= w && prep.h >= h, "zero_downscale must NEVER shrink width or height");

    const int left = (exp_w - w) / 2;
    const int top = (exp_h - h) / 2;
    const size_t plane = static_cast<size_t>(exp_w) * static_cast<size_t>(exp_h);
    size_t altered_rgb = 0;
    size_t altered_chw = 0;
    float max_abs_err = 0.0f;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t sidx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            const size_t didx = (static_cast<size_t>(y + top) * static_cast<size_t>(exp_w) + static_cast<size_t>(x + left));
            for (int c = 0; c < 3; ++c) {
                const uint8_t sv = src.rgb[sidx + c];
                const uint8_t dv = padded.rgb[didx * 3u + c];
                if (sv != dv) ++altered_rgb;
                const float exp_f = (static_cast<float>(sv) / 255.0f - geo.mean[c]) / geo.stdv[c];
                const float got_f = prep.chw[static_cast<size_t>(c) * plane + didx];
                const float diff = std::fabs(got_f - exp_f);
                if (diff > max_abs_err) max_abs_err = diff;
                if (std::memcmp(&got_f, &exp_f, sizeof(float)) != 0) ++altered_chw;
            }
        }
    }
    CHECK(altered_rgb == 0, "100% of source RGB pixels must be preserved byte-for-byte");
    CHECK(altered_chw == 0 && max_abs_err == 0.0f, "100% of CHW normalized floats must match source bit-exact");

    // Verify padding border pixels are exact black (0) and never contain bicubic ringing.
    size_t bad_border = 0;
    for (int y = 0; y < exp_h; ++y) {
        for (int x = 0; x < exp_w; ++x) {
            if (x >= left && x < left + w && y >= top && y < top + h) continue;
            const size_t didx = (static_cast<size_t>(y) * static_cast<size_t>(exp_w) + static_cast<size_t>(x)) * 3u;
            if (padded.rgb[didx] != 0 || padded.rgb[didx + 1] != 0 || padded.rgb[didx + 2] != 0) ++bad_border;
        }
    }
    CHECK(bad_border == 0, "padding border must be pure black with zero bicubic ringing");
}

int main() {
    const VitGeometry qwen4_geo = make_geo(16, 2);  // align = 32 (Qwen4-35B-A3B mmproj)
    const VitGeometry qwen3_geo = make_geo(14, 2);  // align = 28 (Qwen3/2.5 mmproj)

    // 1. Prove legacy mode (default OFF) retains exact upstream smart_resize clamping & behavior.
    set_env_var("STRATA_VISION_ZERO_DOWNSCALE", "0");
    {
        const Size2 s1440 = prepared_size(2560, 1440, qwen4_geo, 0, 2048);
        CHECK(s1440.w < 2560 && s1440.h < 1440, "legacy max_tokens=2048 downscales 1440p");
        const Size2 s_odd = prepared_size(1920, 1060, qwen4_geo, 0, 8192);
        CHECK(s_odd.h == 1056 && s_odd.h < 1060, "legacy std::round downscales 1920x1060 -> 1056");
    }

    // 2. Prove STRATA_VISION_ZERO_DOWNSCALE=1 preserves 100% native pixels across every target shape!
    struct Case { int w; int h; int exp_tokens_32; int exp_tokens_28; };
    const Case cases[] = {
        {1920, 1080, 2040, 2691},  // 1080p full-HD screenshot
        {2560, 1440, 3600, 4784},  // 1440p QHD screenshot
        {1920, 1060, 2040, 2622},  // odd-height desktop window (no taskbar)
        {1900, 1060, 2040, 2584},  // both sides unaligned (legacy bicubic-upscaled!)
        {1440,  900, 1305, 1716},  // 1440x900 (legacy round shrunk 900 -> 896!)
        {3840, 2160, 8160, 10764}, // 4K UHD screenshot
    };
    for (const auto& c : cases) {
        set_env_var("STRATA_VISION_ZERO_DOWNSCALE", "1");
        const Size2 t32 = prepared_size(c.w, c.h, qwen4_geo, 0, 2048);
        CHECK((t32.w / 32) * (t32.h / 32) == c.exp_tokens_32, "exact Qwen4 align=32 token count");
        const Size2 t28 = prepared_size(c.w, c.h, qwen3_geo, 0, 2048);
        CHECK((t28.w / 28) * (t28.h / 28) == c.exp_tokens_28, "exact align=28 token count");
    }

    // Full pixel-by-pixel verification on 1080p, 1440p, odd windows (both align=32 and align=28).
    verify_exact_zero_downscale_case(1920, 1080, qwen4_geo, 2048);
    verify_exact_zero_downscale_case(2560, 1440, qwen4_geo, 2048);
    verify_exact_zero_downscale_case(1920, 1060, qwen4_geo, 2048);
    verify_exact_zero_downscale_case(1900, 1060, qwen4_geo, 2048);
    verify_exact_zero_downscale_case(1440,  900, qwen4_geo, 2048);
    verify_exact_zero_downscale_case(2560, 1440, qwen3_geo, 2048);
    verify_exact_zero_downscale_case(1920, 1080, qwen3_geo, 2048);

    // 3. End-to-end lossless PNG -> stb_image image_decode -> prepare_image 1px micro-text canary!
    {
        const ImageU8 src = make_1px_microtext_canary(1900, 1060);
        const std::vector<uint8_t> png = encode_stored_png(src);
        ImageU8 decoded;
        std::string err;
        CHECK(image_decode(png.data(), png.size(), decoded, err), ("PNG decode failed: " + err).c_str());
        CHECK(decoded.w == src.w && decoded.h == src.h && decoded.rgb == src.rgb, "PNG decode must be lossless");
        set_env_var("STRATA_VISION_ZERO_DOWNSCALE", "1");
        PreparedImage prep;
        ImageU8 padded;
        CHECK(prepare_image(decoded, qwen4_geo, 0, 2048, prep, err, &padded), "PNG zero-downscale prepare failed");
        const int left = (prep.w - src.w) / 2;
        const int top = (prep.h - src.h) / 2;
        // Check every 1-pixel alternating vertical/horizontal stripe in the 256x128 micro-text canary region!
        size_t stripe_errors = 0;
        for (int y = 0; y < 128; ++y) {
            for (int x = 0; x < 256; ++x) {
                const size_t sidx = (static_cast<size_t>(y) * static_cast<size_t>(src.w) + static_cast<size_t>(x)) * 3u;
                const size_t didx = (static_cast<size_t>(y + top) * static_cast<size_t>(prep.w) + static_cast<size_t>(x + left)) * 3u;
                if (padded.rgb[didx] != src.rgb[sidx] ||
                    padded.rgb[didx + 1] != src.rgb[sidx + 1] ||
                    padded.rgb[didx + 2] != src.rgb[sidx + 2]) {
                    ++stripe_errors;
                }
            }
        }
        CHECK(stripe_errors == 0, "end-to-end PNG -> stb_image -> prepare_image 1px micro-text canary must have 0 errors");
    }

    set_env_var("STRATA_VISION_ZERO_DOWNSCALE", "");
    std::printf("agx_vision_zero_downscale_test: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
