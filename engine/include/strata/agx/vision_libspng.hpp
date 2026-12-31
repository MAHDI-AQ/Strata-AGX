#pragma once
// engine/include/strata/agx/vision_libspng.hpp
// libspng-fast-decode: Runtime opt-in (`STRATA_VISION_LIBSPNG=1`, default OFF) fast 8-bit PNG -> RGB8
// decoder using libspng (+ libdeflate), guaranteed 0-LSB memcmp==0 parity vs stb_image.
// Fails closed cleanly to stb_image when disabled, unavailable, or for unsupported PNGs.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef STRATA_HAS_LIBSPNG
#include <spng.h>
#endif

namespace strata::agx {

inline bool vision_libspng_enabled() noexcept {
    const char* raw = std::getenv("STRATA_VISION_LIBSPNG");
    if (!raw || !*raw) return false;
    return std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 ||
           std::strcmp(raw, "on") == 0 || std::strcmp(raw, "yes") == 0;
}

inline bool is_png_magic(const uint8_t* data, size_t n) noexcept {
    static constexpr uint8_t kPngMagic[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    return data != nullptr && n >= 8u && std::memcmp(data, kPngMagic, 8u) == 0;
}

inline void reserve_file_bytes(FILE* f, std::vector<uint8_t>& buf) {
    if (!f) return;
    if (std::fseek(f, 0, SEEK_END) == 0) {
        const long sz = std::ftell(f);
        if (sz > 0 && sz <= 0x7FFFFFFFL) buf.reserve(static_cast<size_t>(sz));
        std::fseek(f, 0, SEEK_SET);
    }
}

template <typename ImageU8T>
inline bool try_decode_png_libspng(const uint8_t* data, size_t n, ImageU8T& out) {
#ifdef STRATA_HAS_LIBSPNG
    if (!vision_libspng_enabled() || !is_png_magic(data, n)) return false;
    struct CtxGuard {
        spng_ctx* ctx = nullptr;
        ~CtxGuard() noexcept {
            if (ctx) spng_ctx_free(ctx);
        }
    } guard{spng_ctx_new(0)};
    if (!guard.ctx) return false;
    if (spng_set_png_buffer(guard.ctx, data, n) != 0) return false;
    spng_ihdr ihdr{};
    if (spng_get_ihdr(guard.ctx, &ihdr) != 0) return false;
    // Strict 0-LSB memcmp==0 fast path vs stb_image: 8-bit non-interlaced RGB/RGBA -> RGB8.
    if (ihdr.width == 0 || ihdr.height == 0 || ihdr.width > 65536u || ihdr.height > 65536u ||
        ihdr.bit_depth != 8 || ihdr.interlace_method != 0 ||
        (ihdr.color_type != SPNG_COLOR_TYPE_TRUECOLOR && ihdr.color_type != SPNG_COLOR_TYPE_TRUECOLOR_ALPHA)) {
        return false;
    }
    size_t out_size = 0;
    if (spng_decoded_image_size(guard.ctx, SPNG_FMT_RGB8, &out_size) != 0) return false;
    const size_t expected = static_cast<size_t>(ihdr.width) * static_cast<size_t>(ihdr.height) * 3u;
    if (out_size != expected || out_size == 0) return false;
    out.rgb.resize(out_size);
    if (spng_decode_image(guard.ctx, out.rgb.data(), out_size, SPNG_FMT_RGB8, 0) != 0) {
        out.rgb.clear();
        return false;
    }
    out.w = static_cast<int>(ihdr.width);
    out.h = static_cast<int>(ihdr.height);
    return true;
#else
    (void) data;
    (void) n;
    (void) out;
    return false;
#endif
}

}  // namespace strata::agx
