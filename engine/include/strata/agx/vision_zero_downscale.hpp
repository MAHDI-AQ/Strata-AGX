#pragma once
// include/strata/agx/vision_zero_downscale.hpp - Opt-in 100% native-resolution pixel preservation
// (`STRATA_VISION_ZERO_DOWNSCALE=1`, default OFF) for `strata-vision` (`terminal/tools/vision/own/`).
//
// When enabled:
//   - NEVER downscales (ignores `max_pixels` shrink and NEVER uses `std::round` which shrinks odd dims).
//   - NEVER bicubic-upscales (zero interpolation / zero blur on 1-pixel micro-text and crisp UI glyphs).
//   - Pads ONLY to the exact ceiling multiple of `align = patch * merge` (`ceil(w/align)*align`,
//     `ceil(h/align)*align`) with an exact 1:1 byte-for-byte copy of every source RGB pixel onto a
//     black canvas (`left = (tw - sw) / 2`, `top = (th - sh) / 2`).
//
// Pure C++17, zero CUDA or third-party dependencies.

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::agx {

inline bool vision_zero_downscale_enabled() noexcept {
    const char* raw = std::getenv("STRATA_VISION_ZERO_DOWNSCALE");
    if (raw == nullptr || raw[0] == '\0') return false;
    std::string s(raw);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return false;
    const size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

inline int ceil_align_dim(int dim, int align) noexcept {
    if (dim <= 0 || align <= 0) return 0;
    const int64_t a = static_cast<int64_t>(align);
    const int64_t d = static_cast<int64_t>(dim);
    return static_cast<int>(((d + a - 1) / a) * a);
}

inline int pad_exact_offset(int src_dim, int target_dim) noexcept {
    return (target_dim > src_dim) ? ((target_dim - src_dim) / 2) : 0;
}

inline void pad_exact_no_resample(const uint8_t* src_rgb, int sw, int sh,
                                  std::vector<uint8_t>& dst_rgb, int tw, int th) {
    if (src_rgb == nullptr || sw <= 0 || sh <= 0 || tw < sw || th < sh) {
        dst_rgb.clear();
        return;
    }
    const size_t total = static_cast<size_t>(tw) * static_cast<size_t>(th) * 3u;
    if (tw == sw && th == sh) {
        dst_rgb.resize(total);
        std::memcpy(dst_rgb.data(), src_rgb, total);
        return;
    }
    dst_rgb.assign(total, 0u);
    const int left = pad_exact_offset(sw, tw);
    const int top = pad_exact_offset(sh, th);
    const size_t row_bytes = static_cast<size_t>(sw) * 3u;
    for (int y = 0; y < sh; ++y) {
        const size_t dst_off = (static_cast<size_t>(y + top) * static_cast<size_t>(tw) + static_cast<size_t>(left)) * 3u;
        const size_t src_off = static_cast<size_t>(y) * row_bytes;
        std::memcpy(dst_rgb.data() + dst_off, src_rgb + src_off, row_bytes);
    }
}

}  // namespace strata::agx
