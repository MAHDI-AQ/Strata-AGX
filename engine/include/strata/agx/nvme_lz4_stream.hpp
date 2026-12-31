#pragma once
// include/strata/agx/nvme_lz4_stream.hpp - AVX2 FP32 byte-plane shuffle + RFC LZ4 block codec
// for NVMe Delta V2/V3 session persistence (`STRATA_NVME_LZ4=1`, default 0).
// Uses exponent-aligned 4-lane FP32 byte-plane shuffle (AVX2 + scalar fallback), 256 KiB tiled
// blocks with per-plane and <92% stream auto-bypass, bounds-checked decompression, and an atomic
// work-stealing thread pool (mutex-guarded worker spawn and sleep/wake).

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__AVX2__) || defined(__SSE4_2__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::core {

/// Foreground inference activity counter: incremented while the serve loop is executing active
/// prefill/decode so background spill writers and async L2 compressors throttle their LZ4 helper
/// threads to 2..4 without starving foreground compute. Foreground L3 restore never enters a
/// background throttle scope and always runs at full 16T.
inline std::atomic<uint32_t>& nvme_lz4_foreground_busy_count() noexcept {
    static std::atomic<uint32_t> cnt{0u};
    return cnt;
}

inline bool nvme_lz4_foreground_is_busy() noexcept {
    return nvme_lz4_foreground_busy_count().load(std::memory_order_acquire) > 0u;
}

struct NvmeLz4ForegroundBusyGuard {
    bool active = false;
    explicit NvmeLz4ForegroundBusyGuard(bool enable = true) noexcept : active(enable) {
        if (active) nvme_lz4_foreground_busy_count().fetch_add(1u, std::memory_order_acq_rel);
    }
    ~NvmeLz4ForegroundBusyGuard() noexcept {
        if (active) nvme_lz4_foreground_busy_count().fetch_sub(1u, std::memory_order_acq_rel);
    }
    NvmeLz4ForegroundBusyGuard(const NvmeLz4ForegroundBusyGuard&) = delete;
    NvmeLz4ForegroundBusyGuard& operator=(const NvmeLz4ForegroundBusyGuard&) = delete;
};

struct NvmeLz4BgThrottleTls {
    bool active = false;
    uint32_t explicit_cap = 0u;
};

inline NvmeLz4BgThrottleTls& nvme_lz4_bg_throttle_tls() noexcept {
    thread_local NvmeLz4BgThrottleTls tls{};
    return tls;
}

inline bool nvme_lz4_in_bg_context() noexcept {
    return nvme_lz4_bg_throttle_tls().active;
}

/// Effective LZ4 worker thread budget for background spill_write / async L2 compression:
/// - `STRATA_SPILL_BG_LZ4_THREADS=N`: explicit override (`1..16`, or `0` to disable cap).
/// - Default: `2..4` threads (2 on <=24T hosts, 3 on 25..47T, 4 on >=48T while foreground busy;
///   up to 4 while foreground idle) so background spill never causes foreground prefill/decode dips.
inline uint32_t nvme_lz4_bg_spill_threads_for_state(bool fg_busy) noexcept {
    if (const char* v = std::getenv("STRATA_SPILL_BG_LZ4_THREADS"); v != nullptr && v[0] != '\0') {
        const int parsed = std::atoi(v);
        if (parsed <= 0) return 0u;  // 0 disables background cap
        return static_cast<uint32_t>(std::min(16, parsed));
    }
    const unsigned hw = std::thread::hardware_concurrency();
    if (fg_busy) {
        if (hw <= 24u) return 2u;
        if (hw < 48u) return 3u;
        return 4u;
    }
    if (hw <= 8u) return 2u;
    return 4u;
}

inline uint32_t nvme_lz4_effective_bg_threads() noexcept {
    const auto& tls = nvme_lz4_bg_throttle_tls();
    const uint32_t dyn = nvme_lz4_bg_spill_threads_for_state(nvme_lz4_foreground_is_busy());
    if (tls.explicit_cap > 0u) {
        return (dyn > 0u) ? std::min(tls.explicit_cap, dyn) : tls.explicit_cap;
    }
    return dyn;
}

struct NvmeLz4BackgroundThrottleScope {
    NvmeLz4BgThrottleTls prev{};
    explicit NvmeLz4BackgroundThrottleScope(uint32_t explicit_cap = 0u) noexcept {
        auto& tls = nvme_lz4_bg_throttle_tls();
        prev = tls;
        tls.active = true;
        tls.explicit_cap = explicit_cap;
    }
    ~NvmeLz4BackgroundThrottleScope() noexcept {
        nvme_lz4_bg_throttle_tls() = prev;
    }
    NvmeLz4BackgroundThrottleScope(const NvmeLz4BackgroundThrottleScope&) = delete;
    NvmeLz4BackgroundThrottleScope& operator=(const NvmeLz4BackgroundThrottleScope&) = delete;
};

/// Opt-in NVMe Delta V2/V3 AVX2 byte-shuffle + streaming LZ4 switch (default OFF under STRATA_Q4_OPT).
inline bool nvme_lz4_enabled() noexcept {
#ifdef STRATA_Q4_OPT
    const char* v = std::getenv("STRATA_NVME_LZ4");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
#else
    return false;
#endif
}

/// Wire constants for NVMe LZ4 stream framing ("NLV1").
inline constexpr uint32_t kNvmeLz4StreamMagic       = 0x31564C4Eu;  // "NLV1"
inline constexpr uint16_t kNvmeLz4StreamVersion     = 1u;
inline constexpr uint32_t kNvmeLz4DefaultBlockBytes = 256u * 1024u; // 256 KiB -> 4 x 64 KiB planes
inline constexpr uint32_t kNvmeLz4BypassThresholdPct = 92u;         // auto-bypass if compressed >= 92% of raw
inline constexpr uint32_t kNvmeLz4MaxBlocks         = 65536u;       // cap at 16 GiB @ 256 KiB/block
inline constexpr size_t   kNvmeLz4MinCompressBytes  = 512u;

enum class NvmeLz4Filter : uint8_t {
    None            = 0,  // Raw RFC LZ4 block (e.g., Q4_0 KV chunks, metadata)
    Fp32ByteShuffle = 1,  // Exponent-aligned (rotl32 1) 4-lane FP32 byte-plane shuffle + per-plane LZ4
};

struct alignas(8) NvmeLz4StreamHeader {
    uint32_t magic;              // kNvmeLz4StreamMagic ("NLV1")
    uint16_t version;            // kNvmeLz4StreamVersion (1)
    uint16_t flags;              // reserved (0)
    uint64_t uncompressed_bytes; // exact total uncompressed payload length
    uint32_t block_size;         // nominal uncompressed block size (e.g., 262144)
    uint32_t num_blocks;         // exact number of block descriptors following header
    uint32_t body_crc32c;        // CRC32C over stream body [body_base .. end), 0 if omitted
    uint32_t header_crc32c;      // CRC32C over bytes [0..28) with header_crc32c == 0
};
static_assert(sizeof(NvmeLz4StreamHeader) == 32, "NvmeLz4StreamHeader must be exactly 32 bytes");

struct alignas(8) NvmeLz4BlockDesc {
    uint32_t raw_bytes;          // uncompressed byte length of this block
    uint32_t stored_bytes;       // compressed/stored byte length in stream body
    uint32_t data_offset;        // offset within stream body (after header + block table)
    uint8_t  filter;             // NvmeLz4Filter
    uint8_t  plane_mask;         // None: 0=raw, 1=LZ4; Fp32ByteShuffle: bits 0..3 per-plane LZ4, 0xFF=unshuffled raw
    uint16_t reserved;           // 0
};
static_assert(sizeof(NvmeLz4BlockDesc) == 16, "NvmeLz4BlockDesc must be exactly 16 bytes");

struct NvmeLz4SectionRef {
    const uint8_t* data = nullptr;
    size_t size = 0;
    NvmeLz4Filter filter = NvmeLz4Filter::None;
};

struct NvmeLz4MutSectionRef {
    uint8_t* data = nullptr;
    size_t size = 0;
};

struct NvmeLz4CompressResult {
    bool ok = false;
    bool bypassed = false;       // true when compressed >= 92% of raw -> caller stores raw with 0% expansion
    uint64_t raw_bytes = 0;
    uint64_t compressed_bytes = 0;
    uint32_t num_blocks = 0;
    uint32_t threads_used = 1;
};

namespace nvme_lz4_detail {

inline uint16_t load_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u16_le(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void store_u64_le(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void copy8(uint8_t* dst, const uint8_t* src) noexcept {
    std::memcpy(dst, src, 8);
}

inline void copy16(uint8_t* dst, const uint8_t* src) noexcept {
    std::memcpy(dst, src, 16);
}

inline unsigned ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<unsigned>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctzll(x));
#else
    unsigned n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

// ---- Runtime SIMD Feature Detection (safe across -mavx2, portable x86_64, ARM64, MSVC) ----

inline bool runtime_avx2_supported() noexcept {
#if defined(__AVX2__)
    return true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return ok;
#else
    return false;
#endif
}

inline bool runtime_sse42_supported() noexcept {
#if defined(__SSE4_2__)
    return true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("sse4.2") != 0;
    }();
    return ok;
#else
    return false;
#endif
}

// ---- Bit-Exact Castagnoli CRC32C (0x82F63B78) with Hardware SSE4.2 Fast Path ----

inline uint32_t crc32c_sw_update(uint32_t crc, const void* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> kTbl = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc = kTbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

#if defined(__SSE4_2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
#if !defined(__SSE4_2__)
__attribute__((target("sse4.2")))
#endif
inline uint32_t crc32c_hw_update(uint32_t crc, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t c = static_cast<uint64_t>(~crc);
    size_t i = 0;
    while (i + 32 <= len) {
        c = _mm_crc32_u64(c, load_u64_le(p + i));
        c = _mm_crc32_u64(c, load_u64_le(p + i + 8));
        c = _mm_crc32_u64(c, load_u64_le(p + i + 16));
        c = _mm_crc32_u64(c, load_u64_le(p + i + 24));
        i += 32;
    }
    while (i + 8 <= len) {
        c = _mm_crc32_u64(c, load_u64_le(p + i));
        i += 8;
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    while (i + 4 <= len) {
        c32 = _mm_crc32_u32(c32, load_u32_le(p + i));
        i += 4;
    }
    while (i < len) {
        c32 = _mm_crc32_u8(c32, p[i]);
        ++i;
    }
    return ~c32;
}
#endif

inline uint32_t crc32c_fast_update(uint32_t crc, const void* data, size_t len) noexcept {
    if (len == 0 || data == nullptr) return crc;
#if defined(__SSE4_2__)
    return crc32c_hw_update(crc, data, len);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    if (runtime_sse42_supported()) {
        return crc32c_hw_update(crc, data, len);
    }
    return crc32c_sw_update(crc, data, len);
#else
    return crc32c_sw_update(crc, data, len);
#endif
}

inline uint32_t crc32c_fast(const void* data, size_t len) noexcept {
    return crc32c_fast_update(0u, data, len);
}

// ---- Exponent-Aligned 4-Lane FP32 Byte-Plane Shuffle (Scalar + AVX2) ----
//
// Each 32-bit IEEE-754 float `u` is rotated left by 1 bit: `r = (u << 1) | (u >> 31)`.
// That places all 8 exponent bits contiguously in byte 3 of `r` independent of sign:
//   plane0[i] = (r >> 24) & 0xFF   // [e7..e0]      all 8 exponent bits (sign-invariant)
//   plane1[i] = (r >> 16) & 0xFF   // [m22..m15]    high mantissa byte
//   plane2[i] = (r >>  8) & 0xFF   // [m14..m7]     mid mantissa byte
//   plane3[i] = (r >>  0) & 0xFF   // [m6..m0 | s]  low mantissa + sign bit
// Exact inverse on unshuffle: reassemble `r` and rotate right by 1 bit: `u = (r >> 1) | (r << 31)`.
// 100% bijective and bit-exact lossless across all 2^32 bit patterns (+0/-0/subnormal/Inf/NaN).

inline void fp32_byte_shuffle_scalar(const uint8_t* src, size_t n_floats,
                                     uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) noexcept {
    for (size_t i = 0; i < n_floats; ++i) {
        const uint32_t u = load_u32_le(src + i * 4u);
        const uint32_t r = (u << 1) | (u >> 31);
        p0[i] = static_cast<uint8_t>(r >> 24);
        p1[i] = static_cast<uint8_t>(r >> 16);
        p2[i] = static_cast<uint8_t>(r >> 8);
        p3[i] = static_cast<uint8_t>(r);
    }
}

inline void fp32_byte_unshuffle_scalar(const uint8_t* p0, const uint8_t* p1,
                                       const uint8_t* p2, const uint8_t* p3,
                                       size_t n_floats, uint8_t* dst) noexcept {
    for (size_t i = 0; i < n_floats; ++i) {
        const uint32_t r = (static_cast<uint32_t>(p0[i]) << 24) |
                           (static_cast<uint32_t>(p1[i]) << 16) |
                           (static_cast<uint32_t>(p2[i]) << 8)  |
                           static_cast<uint32_t>(p3[i]);
        const uint32_t u = (r >> 1) | (r << 31);
        store_u32_le(dst + i * 4u, u);
    }
}

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
inline void fp32_byte_shuffle_avx2(const uint8_t* src, size_t n_floats,
                                   uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) noexcept {
    // In-lane byte-gather mask for 4 uint32s (A, B, C, D):
    // dword 0 = [A3 B3 C3 D3] (plane0), dword 1 = [A2 B2 C2 D2] (plane1),
    // dword 2 = [A1 B1 C1 D1] (plane2), dword 3 = [A0 B0 C0 D0] (plane3).
    const __m256i shuf = _mm256_setr_epi8(
        3, 7, 11, 15,  2, 6, 10, 14,  1, 5, 9, 13,  0, 4, 8, 12,
        3, 7, 11, 15,  2, 6, 10, 14,  1, 5, 9, 13,  0, 4, 8, 12);

    size_t i = 0;
    for (; i + 32 <= n_floats; i += 32) {
        const uint8_t* s = src + i * 4u;
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96));

        // Exponent-align rotl32(v, 1): puts all 8 exponent bits into MSB byte of each dword.
        const __m256i r0 = _mm256_or_si256(_mm256_slli_epi32(v0, 1), _mm256_srli_epi32(v0, 31));
        const __m256i r1 = _mm256_or_si256(_mm256_slli_epi32(v1, 1), _mm256_srli_epi32(v1, 31));
        const __m256i r2 = _mm256_or_si256(_mm256_slli_epi32(v2, 1), _mm256_srli_epi32(v2, 31));
        const __m256i r3 = _mm256_or_si256(_mm256_slli_epi32(v3, 1), _mm256_srli_epi32(v3, 31));

        const __m256i s0 = _mm256_shuffle_epi8(r0, shuf);
        const __m256i s1 = _mm256_shuffle_epi8(r1, shuf);
        const __m256i s2 = _mm256_shuffle_epi8(r2, shuf);
        const __m256i s3 = _mm256_shuffle_epi8(r3, shuf);

        // Pair lo128 (0..15) with hi128 (16..31) so in-lane 4x4 32-bit transpose yields linear 32B planes.
        const __m256i a0 = _mm256_permute2x128_si256(s0, s2, 0x20);
        const __m256i a1 = _mm256_permute2x128_si256(s0, s2, 0x31);
        const __m256i a2 = _mm256_permute2x128_si256(s1, s3, 0x20);
        const __m256i a3 = _mm256_permute2x128_si256(s1, s3, 0x31);

        const __m256i t0 = _mm256_unpacklo_epi32(a0, a1);
        const __m256i t1 = _mm256_unpackhi_epi32(a0, a1);
        const __m256i t2 = _mm256_unpacklo_epi32(a2, a3);
        const __m256i t3 = _mm256_unpackhi_epi32(a2, a3);

        const __m256i out0 = _mm256_unpacklo_epi64(t0, t2);
        const __m256i out1 = _mm256_unpackhi_epi64(t0, t2);
        const __m256i out2 = _mm256_unpacklo_epi64(t1, t3);
        const __m256i out3 = _mm256_unpackhi_epi64(t1, t3);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), out0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), out1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), out2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), out3);
    }
    if (i < n_floats) {
        fp32_byte_shuffle_scalar(src + i * 4u, n_floats - i, p0 + i, p1 + i, p2 + i, p3 + i);
    }
}

#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
inline void fp32_byte_unshuffle_avx2(const uint8_t* p0, const uint8_t* p1,
                                     const uint8_t* p2, const uint8_t* p3,
                                     size_t n_floats, uint8_t* dst) noexcept {
    size_t i = 0;
    for (; i + 32 <= n_floats; i += 32) {
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));

        // Interleave [b0, b1] and [b2, b3] into little-endian uint32 words.
        const __m256i lo_01 = _mm256_unpacklo_epi8(b0, b1);
        const __m256i hi_01 = _mm256_unpackhi_epi8(b0, b1);
        const __m256i lo_23 = _mm256_unpacklo_epi8(b2, b3);
        const __m256i hi_23 = _mm256_unpackhi_epi8(b2, b3);

        const __m256i m0 = _mm256_unpacklo_epi16(lo_01, lo_23);  // lo: r[0..3],   hi: r[16..19]
        const __m256i m1 = _mm256_unpackhi_epi16(lo_01, lo_23);  // lo: r[4..7],   hi: r[20..23]
        const __m256i m2 = _mm256_unpacklo_epi16(hi_01, hi_23);  // lo: r[8..11],  hi: r[24..27]
        const __m256i m3 = _mm256_unpackhi_epi16(hi_01, hi_23);  // lo: r[12..15], hi: r[28..31]

        const __m256i r0 = _mm256_permute2x128_si256(m0, m1, 0x20);  // r[0..7]
        const __m256i r1 = _mm256_permute2x128_si256(m2, m3, 0x20);  // r[8..15]
        const __m256i r2 = _mm256_permute2x128_si256(m0, m1, 0x31);  // r[16..23]
        const __m256i r3 = _mm256_permute2x128_si256(m2, m3, 0x31);  // r[24..31]

        // Undo exponent-align rotate: rotr32(r, 1).
        const __m256i v0 = _mm256_or_si256(_mm256_srli_epi32(r0, 1), _mm256_slli_epi32(r0, 31));
        const __m256i v1 = _mm256_or_si256(_mm256_srli_epi32(r1, 1), _mm256_slli_epi32(r1, 31));
        const __m256i v2 = _mm256_or_si256(_mm256_srli_epi32(r2, 1), _mm256_slli_epi32(r2, 31));
        const __m256i v3 = _mm256_or_si256(_mm256_srli_epi32(r3, 1), _mm256_slli_epi32(r3, 31));

        uint8_t* d = dst + i * 4u;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 64), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 96), v3);
    }
    if (i < n_floats) {
        fp32_byte_unshuffle_scalar(p0 + i, p1 + i, p2 + i, p3 + i, n_floats - i, dst + i * 4u);
    }
}
#endif

// ---- Audited RFC-Standard LZ4 Block Compressor (Stack L1D Hash Table, Early-Abort Cap) ----

template <typename TableT>
inline size_t lz4_compress_block_impl(const uint8_t* src, size_t src_size,
                                      uint8_t* dst, size_t dst_cap) noexcept {
    if (src_size == 0) return 0;
    if (src == nullptr || dst == nullptr || dst_cap == 0) return 0;

    constexpr int kHashLog = 12;
    constexpr size_t kHashSize = size_t(1) << kHashLog;
    constexpr size_t kMinMatch = 4;
    constexpr size_t kMfLimit = 12;
    constexpr size_t kLastLiterals = 5;
    constexpr uint32_t kHashMul = 2654435761u;

    TableT table[kHashSize];
    std::memset(table, 0, sizeof(table));

    const uint8_t* ip = src;
    const uint8_t* anchor = src;
    const uint8_t* const iend = src + src_size;
    const uint8_t* const mflimit = (src_size > kMfLimit) ? (iend - kMfLimit) : src;
    const uint8_t* const matchlimit = (src_size > kLastLiterals) ? (iend - kLastLiterals) : src;

    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_cap;

    auto write_len = [&](size_t len) noexcept -> bool {
        while (len >= 255u) {
            if (op >= oend) return false;
            *op++ = 255u;
            len -= 255u;
        }
        if (op >= oend) return false;
        *op++ = static_cast<uint8_t>(len);
        return true;
    };

    if (src_size > kMfLimit) {
        const uint32_t h0 = (load_u32_le(ip) * kHashMul) >> (32 - kHashLog);
        table[h0] = 0;
        ++ip;

        while (ip < mflimit) {
            const uint8_t* match = nullptr;
            size_t step = 1;
            size_t search_miss = 64;
            for (;;) {
                const uint32_t v = load_u32_le(ip);
                const uint32_t h = (v * kHashMul) >> (32 - kHashLog);
                const uint32_t ref_off = static_cast<uint32_t>(table[h]);
                const uint32_t cur_off = static_cast<uint32_t>(ip - src);
                table[h] = static_cast<TableT>(cur_off);
                if (cur_off > ref_off && (cur_off - ref_off) <= 65535u &&
                    load_u32_le(src + ref_off) == v) {
                    match = src + ref_off;
                    break;
                }
                ip += step;
                if (ip >= mflimit) break;
                step = (search_miss++ >> 6);
            }
            if (ip >= mflimit || match == nullptr) break;

            // Backward match extension up to anchor (improves ratio on aligned float exponents).
            while (ip > anchor && match > src && ip[-1] == match[-1]) {
                --ip;
                --match;
            }

            // Emit literals [anchor .. ip)
            const size_t lit_len = static_cast<size_t>(ip - anchor);
            if (op >= oend) return 0;
            uint8_t* const token = op++;
            if (lit_len >= 15u) {
                *token = 0xF0u;
                if (!write_len(lit_len - 15u)) return 0;
            } else {
                *token = static_cast<uint8_t>(lit_len << 4);
            }
            if (static_cast<size_t>(oend - op) < lit_len + 2u) return 0;
            if (lit_len > 0u) {
                std::memcpy(op, anchor, lit_len);
                op += lit_len;
            }

            // Emit 16-bit match offset
            const uint16_t offset = static_cast<uint16_t>(ip - match);
            store_u16_le(op, offset);
            op += 2;

            // Fast 64-bit match length extension
            ip += kMinMatch;
            match += kMinMatch;
            const uint8_t* const match_start = ip;
            while (ip + 8 <= matchlimit) {
                const uint64_t diff = load_u64_le(ip) ^ load_u64_le(match);
                if (diff != 0ULL) {
                    ip += static_cast<size_t>(ctz64(diff) >> 3);
                    goto match_done;
                }
                ip += 8;
                match += 8;
            }
            while (ip < matchlimit && *ip == *match) {
                ++ip;
                ++match;
            }
        match_done:
            const size_t ml = static_cast<size_t>(ip - match_start);
            if (ml >= 15u) {
                *token |= 0x0Fu;
                if (!write_len(ml - 15u)) return 0;
            } else {
                *token |= static_cast<uint8_t>(ml);
            }
            anchor = ip;

            // Refresh hash just before next match search (improves back-to-back runs).
            if (ip < mflimit && ip > src + 2) {
                const uint32_t hp = (load_u32_le(ip - 2) * kHashMul) >> (32 - kHashLog);
                table[hp] = static_cast<TableT>(static_cast<uint32_t>((ip - 2) - src));
            }
        }
    }

    // Emit final literals [anchor .. iend)
    const size_t last_lit = static_cast<size_t>(iend - anchor);
    if (op >= oend) return 0;
    if (last_lit >= 15u) {
        *op++ = 0xF0u;
        if (!write_len(last_lit - 15u)) return 0;
    } else {
        *op++ = static_cast<uint8_t>(last_lit << 4);
    }
    if (static_cast<size_t>(oend - op) < last_lit) return 0;
    if (last_lit > 0u) {
        std::memcpy(op, anchor, last_lit);
        op += last_lit;
    }
    return static_cast<size_t>(op - dst);
}

// ---- Persistent Lazy 16T Work-Stealing Worker Pool (atomic job claim; mutex-guarded spawn/wake) ----

class NvmeLz4WorkerPool {
public:
    static constexpr uint32_t kMaxWorkers = 16u;
    static constexpr uint32_t kMaxConcurrentJobs = 16u;

    static NvmeLz4WorkerPool& instance() {
        static NvmeLz4WorkerPool pool;
        return pool;
    }

    static uint32_t default_thread_count() noexcept {
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw <= 1u) return 1u;
        return hw < kMaxWorkers ? hw : kMaxWorkers;
    }

    uint32_t active_worker_count() const noexcept {
        return worker_count_.load(std::memory_order_acquire);
    }

    // Runs fn(block_idx) across [0, n_blocks) using up to `req_threads` threads (caller + helpers).
    // Supports up to 16 concurrent callers via atomic job-slot claiming (worker spawn/sleep-wake
    // use mutexes), with inline fallback if all job slots are saturated or called recursively.
    uint32_t parallel_for(uint32_t n_blocks, uint32_t req_threads,
                          const std::function<void(uint32_t)>& fn) {
        if (n_blocks == 0u) return 1u;
        const uint32_t target = (req_threads == 0u) ? default_thread_count() : std::min(req_threads, kMaxWorkers);
        const uint32_t eff_threads = std::min(target, n_blocks);
        if (eff_threads <= 1u || in_worker_flag()) {
            for (uint32_t b = 0; b < n_blocks; ++b) fn(b);
            return 1u;
        }

        const uint32_t need_helpers = eff_threads - 1u;
        ensure_workers(need_helpers);

        // Lock-free claim of one of 16 concurrent job slots.
        uint32_t slot_id = kMaxConcurrentJobs;
        const uint32_t start_probe =
            slot_hint_.fetch_add(1u, std::memory_order_relaxed) & (kMaxConcurrentJobs - 1u);
        for (uint32_t k = 0; k < kMaxConcurrentJobs; ++k) {
            const uint32_t cand = (start_probe + k) & (kMaxConcurrentJobs - 1u);
            uint32_t expected = 0u;
            if (jobs_[cand].state.compare_exchange_strong(
                    expected, 1u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                slot_id = cand;
                break;
            }
        }
        if (slot_id == kMaxConcurrentJobs) {
            for (uint32_t b = 0; b < n_blocks; ++b) fn(b);
            return 1u;
        }

        JobSlot& job = jobs_[slot_id];
        job.fn = &fn;
        job.n_blocks = n_blocks;
        job.max_helpers = need_helpers;
        job.next_block.store(0u, std::memory_order_relaxed);
        job.done_blocks.store(0u, std::memory_order_relaxed);
        job.in_flight.store(0u, std::memory_order_relaxed);
        job.active_helpers.store(0u, std::memory_order_relaxed);

        const uint32_t bit = 1u << slot_id;
        active_mask_.fetch_or(bit, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lk(wake_mu_);
            work_cv_.notify_all();
        }

        // Caller thread participates as worker 0 for zero-idle latency.
        {
            struct InWorkerGuard {
                bool prev;
                InWorkerGuard() noexcept : prev(in_worker_flag()) { in_worker_flag() = true; }
                ~InWorkerGuard() noexcept { in_worker_flag() = prev; }
            } worker_guard;
            for (;;) {
                const uint32_t b = job.next_block.fetch_add(1u, std::memory_order_relaxed);
                if (b >= n_blocks) break;
                fn(b);
                job.done_blocks.fetch_add(1u, std::memory_order_release);
            }
        }

        // Wait until all blocks are finished, then atomically unpublish the slot bit BEFORE
        // checking `in_flight == 0` under seq_cst (Dekker fence: zero race on `job.fn`).
        while (job.done_blocks.load(std::memory_order_acquire) < n_blocks) {
            cpu_relax();
        }
        active_mask_.fetch_and(~bit, std::memory_order_seq_cst);
        while (job.in_flight.load(std::memory_order_seq_cst) != 0u) {
            cpu_relax();
        }

        job.fn = nullptr;
        job.n_blocks = 0u;
        job.max_helpers = 0u;
        job.state.store(0u, std::memory_order_release);
        return eff_threads;
    }

private:
    struct alignas(64) JobSlot {
        std::atomic<uint32_t> state{0u};          // 0 = free, 1 = active
        const std::function<void(uint32_t)>* fn = nullptr;
        uint32_t n_blocks = 0u;
        uint32_t max_helpers = 0u;
        std::atomic<uint32_t> next_block{0u};
        std::atomic<uint32_t> done_blocks{0u};
        std::atomic<uint32_t> in_flight{0u};
        std::atomic<uint32_t> active_helpers{0u};
    };

    static inline bool& in_worker_flag() noexcept {
        thread_local bool in_worker = false;
        return in_worker;
    }

    static inline void lower_worker_thread_priority() noexcept {
#if defined(_WIN32)
        (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
        const long tid = ::syscall(SYS_gettid);
        (void) ::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 10);
        constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
        (void) ::syscall(SYS_ioprio_set, kWhoProcess, static_cast<int>(tid),
                         (kClassBestEffort << kClassShift) | kLowest);
#endif
    }

    static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    NvmeLz4WorkerPool() = default;

    ~NvmeLz4WorkerPool() {
        stop_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            work_cv_.notify_all();
        }
        std::lock_guard<std::mutex> slk(spawn_mu_);
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        worker_count_.store(0u, std::memory_order_release);
    }

    NvmeLz4WorkerPool(const NvmeLz4WorkerPool&) = delete;
    NvmeLz4WorkerPool& operator=(const NvmeLz4WorkerPool&) = delete;

    void ensure_workers(uint32_t need_helpers) {
        const uint32_t cap = kMaxWorkers - 1u;
        const uint32_t want = std::min(need_helpers, cap);
        if (worker_count_.load(std::memory_order_acquire) >= want) return;
        std::lock_guard<std::mutex> lk(spawn_mu_);
        while (workers_.size() < want) {
            const uint32_t wid = static_cast<uint32_t>(workers_.size());
            workers_.emplace_back([this, wid] { worker_loop(wid); });
            worker_count_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
        }
    }

    bool try_help_one_job(uint32_t wid) noexcept {
        const uint32_t mask = active_mask_.load(std::memory_order_acquire);
        if (mask == 0u) return false;
        bool did_work = false;
        for (uint32_t k = 0; k < kMaxConcurrentJobs; ++k) {
            const uint32_t s = (wid + k) & (kMaxConcurrentJobs - 1u);
            const uint32_t bit = 1u << s;
            if ((mask & bit) == 0u) continue;
            JobSlot& job = jobs_[s];

            // Dekker enter: increment in_flight BEFORE re-checking active_mask_ under seq_cst
            // and BEFORE reading any non-atomic field (`job.n_blocks`, `job.max_helpers`, `job.fn`).
            job.in_flight.fetch_add(1u, std::memory_order_seq_cst);
            if ((active_mask_.load(std::memory_order_seq_cst) & bit) != 0u) {
                const uint32_t n_blocks = job.n_blocks;
                if (job.next_block.load(std::memory_order_relaxed) < n_blocks) {
                    const uint32_t helpers_now = job.active_helpers.fetch_add(1u, std::memory_order_acq_rel);
                    if (helpers_now < job.max_helpers) {
                        const auto* fn = job.fn;
                        if (fn != nullptr) {
                            struct InWorkerGuard {
                                bool prev;
                                InWorkerGuard() noexcept : prev(in_worker_flag()) { in_worker_flag() = true; }
                                ~InWorkerGuard() noexcept { in_worker_flag() = prev; }
                            } worker_guard;
                            for (;;) {
                                const uint32_t b = job.next_block.fetch_add(1u, std::memory_order_relaxed);
                                if (b >= n_blocks) break;
                                (*fn)(b);
                                job.done_blocks.fetch_add(1u, std::memory_order_release);
                                did_work = true;
                            }
                        }
                    }
                    job.active_helpers.fetch_sub(1u, std::memory_order_release);
                }
            }
            job.in_flight.fetch_sub(1u, std::memory_order_seq_cst);
        }
        return did_work;
    }

    void worker_loop(uint32_t wid) {
        lower_worker_thread_priority();
        uint32_t empty_polls = 0u;
        for (;;) {
            if (try_help_one_job(wid)) {
                empty_polls = 0u;
                continue;
            }
            if (active_mask_.load(std::memory_order_acquire) != 0u) {
                if (++empty_polls < 64u) {
                    cpu_relax();
                } else {
                    std::this_thread::yield();
                }
                if (stop_.load(std::memory_order_acquire)) return;
                continue;
            }
            empty_polls = 0u;
            // Brief spin before sleeping to absorb back-to-back chunk bursts with ~0 us wakeup;
            // shorten spin when foreground compute is busy so idle helpers yield cores immediately.
            const int max_spins = nvme_lz4_foreground_is_busy() ? 8 : 64;
            bool found = false;
            for (int spin = 0; spin < max_spins; ++spin) {
                if (active_mask_.load(std::memory_order_acquire) != 0u) {
                    found = true;
                    break;
                }
                if (stop_.load(std::memory_order_acquire)) return;
                cpu_relax();
            }
            if (found) continue;

            sleeping_workers_.fetch_add(1u, std::memory_order_seq_cst);
            {
                std::unique_lock<std::mutex> lk(wake_mu_);
                work_cv_.wait(lk, [this] {
                    return stop_.load(std::memory_order_seq_cst) ||
                           active_mask_.load(std::memory_order_seq_cst) != 0u;
                });
            }
            sleeping_workers_.fetch_sub(1u, std::memory_order_seq_cst);
            if (stop_.load(std::memory_order_acquire) &&
                active_mask_.load(std::memory_order_acquire) == 0u) {
                return;
            }
        }
    }

    std::array<JobSlot, kMaxConcurrentJobs> jobs_{};
    std::atomic<uint32_t> active_mask_{0u};
    std::atomic<uint32_t> slot_hint_{0u};
    std::atomic<uint32_t> worker_count_{0u};
    std::atomic<uint32_t> sleeping_workers_{0u};
    std::atomic<bool> stop_{false};
    std::mutex spawn_mu_;
    std::mutex wake_mu_;
    std::condition_variable work_cv_;
    std::vector<std::thread> workers_;
};

}  // namespace nvme_lz4_detail

// =================================================================================================
// Public Low-Level API: AVX2 Byte-Shuffle, Fast CRC32C, & RFC-Standard LZ4 Block Codec
// =================================================================================================

inline bool nvme_lz4_avx2_available() noexcept {
    return nvme_lz4_detail::runtime_avx2_supported();
}

inline uint32_t nvme_lz4_crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    return nvme_lz4_detail::crc32c_fast_update(crc, data, len);
}

inline uint32_t nvme_lz4_crc32c(const void* data, size_t len) noexcept {
    return nvme_lz4_detail::crc32c_fast(data, len);
}

inline void fp32_byte_shuffle(const uint8_t* src, size_t n_floats,
                              uint8_t* p0, uint8_t* p1, uint8_t* p2, uint8_t* p3) noexcept {
    if (n_floats == 0) return;
#if defined(__AVX2__)
    nvme_lz4_detail::fp32_byte_shuffle_avx2(src, n_floats, p0, p1, p2, p3);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    if (nvme_lz4_detail::runtime_avx2_supported()) {
        nvme_lz4_detail::fp32_byte_shuffle_avx2(src, n_floats, p0, p1, p2, p3);
        return;
    }
    nvme_lz4_detail::fp32_byte_shuffle_scalar(src, n_floats, p0, p1, p2, p3);
#else
    nvme_lz4_detail::fp32_byte_shuffle_scalar(src, n_floats, p0, p1, p2, p3);
#endif
}

inline void fp32_byte_unshuffle(const uint8_t* p0, const uint8_t* p1,
                                const uint8_t* p2, const uint8_t* p3,
                                size_t n_floats, uint8_t* dst) noexcept {
    if (n_floats == 0) return;
#if defined(__AVX2__)
    nvme_lz4_detail::fp32_byte_unshuffle_avx2(p0, p1, p2, p3, n_floats, dst);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    if (nvme_lz4_detail::runtime_avx2_supported()) {
        nvme_lz4_detail::fp32_byte_unshuffle_avx2(p0, p1, p2, p3, n_floats, dst);
        return;
    }
    nvme_lz4_detail::fp32_byte_unshuffle_scalar(p0, p1, p2, p3, n_floats, dst);
#else
    nvme_lz4_detail::fp32_byte_unshuffle_scalar(p0, p1, p2, p3, n_floats, dst);
#endif
}

inline size_t lz4_block_compress_bound(size_t src_size) noexcept {
    if (src_size > (SIZE_MAX - 16u) - (src_size / 255u)) return 0;
    return src_size + (src_size / 255u) + 16u;
}

/// RFC-standard LZ4 block compressor. Returns compressed byte count, or 0 if dst_cap is exceeded
/// (enabling fast early-abort when caller caps dst_cap at a compressibility budget).
inline size_t lz4_block_compress(const uint8_t* src, size_t src_size,
                                 uint8_t* dst, size_t dst_cap) noexcept {
    if (src_size == 0 || dst_cap == 0) return 0;
    if (src_size <= 65536u) {
        return nvme_lz4_detail::lz4_compress_block_impl<uint16_t>(src, src_size, dst, dst_cap);
    }
    if (src_size > UINT32_MAX) return 0;
    return nvme_lz4_detail::lz4_compress_block_impl<uint32_t>(src, src_size, dst, dst_cap);
}

/// Strictly bounds-checked RFC-standard LZ4 block decompressor.
/// Hardened against truncated inputs, integer-overflow extended lengths, offset == 0,
/// offset > written bytes, output overrun, and trailing garbage bytes.
inline bool lz4_block_decompress_safe(const uint8_t* src, size_t src_size,
                                      uint8_t* dst, size_t dst_size) noexcept {
    if (dst_size == 0) return src_size == 0;
    if (src == nullptr || dst == nullptr || src_size == 0) return false;

    const uint8_t* ip = src;
    const uint8_t* const iend = src + src_size;
    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_size;

    while (ip < iend) {
        const uint8_t token = *ip++;
        size_t lit_len = static_cast<size_t>(token >> 4);
        const size_t out_rem_lit = static_cast<size_t>(oend - op);
        if (lit_len > out_rem_lit) return false;
        if (lit_len == 15u) {
            uint8_t s = 0;
            do {
                if (ip >= iend) return false;
                s = *ip++;
                if (static_cast<size_t>(s) > out_rem_lit - lit_len) return false;
                lit_len += static_cast<size_t>(s);
            } while (s == 255u);
        }
        if (lit_len > static_cast<size_t>(iend - ip)) return false;

        if (lit_len > 0u) {
            if (lit_len <= 16u && static_cast<size_t>(iend - ip) >= 16u && out_rem_lit >= 16u) {
                nvme_lz4_detail::copy16(op, ip);
            } else {
                std::memcpy(op, ip, lit_len);
            }
            ip += lit_len;
            op += lit_len;
        }

        // RFC LZ4: last sequence ends immediately after literals (no offset/match).
        if (ip >= iend) break;

        if (static_cast<size_t>(iend - ip) < 2u) return false;
        const uint16_t offset = nvme_lz4_detail::load_u16_le(ip);
        ip += 2;
        if (offset == 0u || static_cast<size_t>(offset) > static_cast<size_t>(op - dst)) return false;

        size_t match_len = static_cast<size_t>(token & 0x0Fu) + 4u;
        const size_t out_rem_m = static_cast<size_t>(oend - op);
        if (match_len > out_rem_m) return false;
        if ((token & 0x0Fu) == 15u) {
            uint8_t s = 0;
            do {
                if (ip >= iend) return false;
                s = *ip++;
                if (static_cast<size_t>(s) > out_rem_m - match_len) return false;
                match_len += static_cast<size_t>(s);
            } while (s == 255u);
        }

        const uint8_t* match = op - offset;
        uint8_t* const match_end = op + match_len;

        if (offset >= 16u) {
            if (match_len <= 16u && out_rem_m >= 16u) {
                nvme_lz4_detail::copy16(op, match);
                op = match_end;
            } else {
                while (op + 16 <= match_end) {
                    nvme_lz4_detail::copy16(op, match);
                    op += 16;
                    match += 16;
                }
                const size_t tail = static_cast<size_t>(match_end - op);
                if (tail > 0u) {
                    std::memcpy(op, match, tail);
                    op = match_end;
                }
            }
        } else if (offset == 1u) {
            std::memset(op, match[0], match_len);
            op = match_end;
        } else if (offset >= 8u) {
            while (op + 8 <= match_end) {
                nvme_lz4_detail::copy8(op, match);
                op += 8;
                match += 8;
            }
            while (op < match_end) *op++ = *match++;
        } else if (offset == 2u) {
            const uint16_t p2 = nvme_lz4_detail::load_u16_le(match);
            const uint64_t p8 = static_cast<uint64_t>(p2) |
                                (static_cast<uint64_t>(p2) << 16) |
                                (static_cast<uint64_t>(p2) << 32) |
                                (static_cast<uint64_t>(p2) << 48);
            while (op + 8 <= match_end) {
                nvme_lz4_detail::store_u64_le(op, p8);
                op += 8;
            }
            size_t k = 0;
            while (op < match_end) {
                *op++ = match[k & 1u];
                ++k;
            }
        } else if (offset == 4u) {
            const uint32_t p4 = nvme_lz4_detail::load_u32_le(match);
            const uint64_t p8 = static_cast<uint64_t>(p4) | (static_cast<uint64_t>(p4) << 32);
            while (op + 8 <= match_end) {
                nvme_lz4_detail::store_u64_le(op, p8);
                op += 8;
            }
            size_t k = 0;
            while (op < match_end) {
                *op++ = match[k & 3u];
                ++k;
            }
        } else {
            // Overlapping small offsets {3, 5, 6, 7}: strict byte-wise copy guarantees exact RLE semantics.
            while (op < match_end) *op++ = *match++;
        }
    }

    return ip == iend && op == oend;
}

// =================================================================================================
// Public Streaming Multi-Block API ("NLV1"): Parallel Compress / Decompress with 92% Auto-Bypass
// =================================================================================================

/// Compress one or more typed sections into an "NLV1" streaming container.
/// If compressed output is >= `bypass_pct`% of raw size (default 92%), sets `res.bypassed = true`,
/// clears `out`, and returns `res.ok = true` so callers store raw bytes with 0% expansion.
inline NvmeLz4CompressResult nvme_lz4_compress_sections(
    const NvmeLz4SectionRef* sections,
    size_t n_sections,
    std::vector<uint8_t>& out,
    uint32_t block_size = kNvmeLz4DefaultBlockBytes,
    uint32_t max_threads = 0,
    uint32_t bypass_pct = kNvmeLz4BypassThresholdPct,
    bool compute_body_crc = false) {
    NvmeLz4CompressResult res{};
    out.clear();

    if (block_size < 4096u || (block_size % 4u) != 0u) block_size = kNvmeLz4DefaultBlockBytes;

    struct BlockJob {
        const uint8_t* src = nullptr;
        uint32_t raw_bytes = 0;
        NvmeLz4Filter filter = NvmeLz4Filter::None;
    };

    std::vector<BlockJob> jobs;
    uint64_t total_raw = 0;
    for (size_t si = 0; si < n_sections; ++si) {
        const auto& sec = sections[si];
        if (sec.size == 0) continue;
        if (sec.data == nullptr) return res;
        if (sec.size > UINT64_MAX - total_raw) return res;
        total_raw += sec.size;
        size_t off = 0;
        while (off < sec.size) {
            const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(block_size, sec.size - off));
            jobs.push_back(BlockJob{sec.data + off, chunk, sec.filter});
            off += chunk;
        }
    }
    res.raw_bytes = total_raw;
    res.num_blocks = static_cast<uint32_t>(jobs.size());

    if (total_raw < kNvmeLz4MinCompressBytes || jobs.empty() || jobs.size() > kNvmeLz4MaxBlocks) {
        res.ok = true;
        res.bypassed = true;
        res.compressed_bytes = total_raw;
        return res;
    }

    const uint32_t n_blocks = static_cast<uint32_t>(jobs.size());
    std::vector<std::vector<uint8_t>> block_out(n_blocks);
    std::vector<uint8_t> block_filter(n_blocks, 0u);
    std::vector<uint8_t> block_plane_mask(n_blocks, 0u);

    auto compress_one = [&](uint32_t bi) {
        const BlockJob& job = jobs[bi];
        const uint32_t raw_n = job.raw_bytes;
        auto& dst = block_out[bi];

        if (job.filter == NvmeLz4Filter::Fp32ByteShuffle && raw_n >= 128u) {
            block_filter[bi] = static_cast<uint8_t>(NvmeLz4Filter::Fp32ByteShuffle);
            const uint32_t n_floats = raw_n / 4u;
            const uint32_t tail = raw_n & 3u;

            // L2-hot thread-local scratch (<= 256 KiB shuffled planes + <= 64 KiB LZ4 temp).
            thread_local std::vector<uint8_t> tl_planes;
            thread_local std::vector<uint8_t> tl_comp;
            const size_t need_planes = static_cast<size_t>(n_floats) * 4u;
            if (tl_planes.size() < need_planes) tl_planes.resize(need_planes);
            if (tl_comp.size() < n_floats) tl_comp.resize(n_floats);

            uint8_t* const p0 = tl_planes.data();
            uint8_t* const p1 = p0 + n_floats;
            uint8_t* const p2 = p1 + n_floats;
            uint8_t* const p3 = p2 + n_floats;
            fp32_byte_shuffle(job.src, n_floats, p0, p1, p2, p3);

            uint8_t* const planes[4] = {p0, p1, p2, p3};
            // Reserve worst-case 16 + raw_n so we never reallocate while assembling planes.
            dst.resize(16u + raw_n);
            uint8_t* wp = dst.data() + 16u;
            uint32_t plane_sz[4] = {0u, 0u, 0u, 0u};
            uint8_t pmask = 0u;
            // Per-plane cap at ~96% so only genuinely compressible planes pay LZ4 decode cost;
            // incompressible mantissa planes stay zero-copy RAW during decompression.
            const size_t max_plane_comp = (static_cast<size_t>(n_floats) * 96u) / 100u;

            for (uint32_t k = 0; k < 4u; ++k) {
                const size_t c = (max_plane_comp > 0u)
                    ? lz4_block_compress(planes[k], n_floats, tl_comp.data(), max_plane_comp)
                    : 0u;
                if (c > 0u && c <= max_plane_comp) {
                    pmask |= static_cast<uint8_t>(1u << k);
                    plane_sz[k] = static_cast<uint32_t>(c);
                    std::memcpy(wp, tl_comp.data(), c);
                    wp += c;
                } else {
                    plane_sz[k] = n_floats;
                    std::memcpy(wp, planes[k], n_floats);
                    wp += n_floats;
                }
            }
            if (tail > 0u) {
                std::memcpy(wp, job.src + static_cast<size_t>(n_floats) * 4u, tail);
                wp += tail;
            }
            const size_t total_stored = static_cast<size_t>(wp - dst.data());
            if (pmask == 0u || total_stored >= raw_n) {
                // No plane compressed usefully -> emit unshuffled RAW so decode is a single memcpy.
                dst.resize(raw_n);
                std::memcpy(dst.data(), job.src, raw_n);
                block_plane_mask[bi] = 0xFFu;
            } else {
                nvme_lz4_detail::store_u32_le(dst.data() + 0, plane_sz[0]);
                nvme_lz4_detail::store_u32_le(dst.data() + 4, plane_sz[1]);
                nvme_lz4_detail::store_u32_le(dst.data() + 8, plane_sz[2]);
                nvme_lz4_detail::store_u32_le(dst.data() + 12, plane_sz[3]);
                dst.resize(total_stored);
                block_plane_mask[bi] = pmask;
            }
        } else {
            block_filter[bi] = static_cast<uint8_t>(NvmeLz4Filter::None);
            const size_t max_comp = (static_cast<size_t>(raw_n) * 96u) / 100u;
            dst.resize(max_comp > 0u ? max_comp : 1u);
            const size_t c = (max_comp > 0u)
                ? lz4_block_compress(job.src, raw_n, dst.data(), max_comp)
                : 0u;
            if (c > 0u && c <= max_comp) {
                dst.resize(c);
                block_plane_mask[bi] = 1u;
            } else {
                dst.resize(raw_n);
                std::memcpy(dst.data(), job.src, raw_n);
                block_plane_mask[bi] = 0u;
            }
        }
    };

    uint32_t eff_req_threads = (total_raw < size_t(512) * 1024u) ? 1u : max_threads;
    if (eff_req_threads != 1u && nvme_lz4_in_bg_context()) {
        const uint32_t bg_cap = nvme_lz4_effective_bg_threads();
        if (bg_cap > 0u) {
            eff_req_threads = (eff_req_threads == 0u) ? bg_cap : std::min(eff_req_threads, bg_cap);
        }
    }
    res.threads_used = nvme_lz4_detail::NvmeLz4WorkerPool::instance().parallel_for(
        n_blocks, eff_req_threads, compress_one);

    const uint64_t table_bytes = static_cast<uint64_t>(n_blocks) * sizeof(NvmeLz4BlockDesc);
    uint64_t body_bytes = 0;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        if (block_out[bi].size() > UINT32_MAX || body_bytes > UINT32_MAX - block_out[bi].size()) {
            res.ok = true;
            res.bypassed = true;
            res.compressed_bytes = total_raw;
            return res;
        }
        body_bytes += block_out[bi].size();
    }

    const uint64_t total_stream_bytes = sizeof(NvmeLz4StreamHeader) + table_bytes + body_bytes;
    const uint64_t threshold_bytes = (total_raw * static_cast<uint64_t>(bypass_pct)) / 100ULL;
    if (bypass_pct < 100u && total_stream_bytes >= threshold_bytes) {
        res.ok = true;
        res.bypassed = true;
        res.compressed_bytes = total_raw;
        return res;
    }

    out.resize(static_cast<size_t>(total_stream_bytes));
    const size_t body_base = sizeof(NvmeLz4StreamHeader) + static_cast<size_t>(table_bytes);
    uint32_t cur_off = 0;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        NvmeLz4BlockDesc d{};
        d.raw_bytes = jobs[bi].raw_bytes;
        d.stored_bytes = static_cast<uint32_t>(block_out[bi].size());
        d.data_offset = cur_off;
        d.filter = block_filter[bi];
        d.plane_mask = block_plane_mask[bi];
        d.reserved = 0u;
        std::memcpy(out.data() + sizeof(NvmeLz4StreamHeader) + static_cast<size_t>(bi) * sizeof(NvmeLz4BlockDesc),
                    &d, sizeof(d));
        if (d.stored_bytes > 0u) {
            std::memcpy(out.data() + body_base + cur_off, block_out[bi].data(), d.stored_bytes);
        }
        cur_off += d.stored_bytes;
    }

    NvmeLz4StreamHeader hdr{};
    hdr.magic = kNvmeLz4StreamMagic;
    hdr.version = kNvmeLz4StreamVersion;
    hdr.flags = 0u;
    hdr.uncompressed_bytes = total_raw;
    hdr.block_size = block_size;
    hdr.num_blocks = n_blocks;
    hdr.body_crc32c = compute_body_crc
        ? nvme_lz4_crc32c(out.data() + body_base, static_cast<size_t>(body_bytes))
        : 0u;
    hdr.header_crc32c = 0u;
    hdr.header_crc32c = nvme_lz4_crc32c(&hdr, sizeof(hdr) - sizeof(hdr.header_crc32c));
    std::memcpy(out.data(), &hdr, sizeof(hdr));

    res.ok = true;
    res.bypassed = false;
    res.compressed_bytes = total_stream_bytes;
    return res;
}

/// Convenience single-buffer streaming compressor.
inline NvmeLz4CompressResult nvme_lz4_compress(
    const uint8_t* src,
    size_t src_size,
    std::vector<uint8_t>& out,
    NvmeLz4Filter filter = NvmeLz4Filter::Fp32ByteShuffle,
    uint32_t block_size = kNvmeLz4DefaultBlockBytes,
    uint32_t max_threads = 0,
    uint32_t bypass_pct = kNvmeLz4BypassThresholdPct,
    bool compute_body_crc = false) {
    const NvmeLz4SectionRef sec{src, src_size, filter};
    return nvme_lz4_compress_sections(&sec, 1, out, block_size, max_threads, bypass_pct, compute_body_crc);
}

/// Validate "NLV1" stream header and extract exact uncompressed byte count without decompressing.
inline bool nvme_lz4_inspect_header(const uint8_t* src, size_t src_size,
                                    NvmeLz4StreamHeader& out_hdr) noexcept {
    if (src == nullptr || src_size < sizeof(NvmeLz4StreamHeader)) return false;
    NvmeLz4StreamHeader h{};
    std::memcpy(&h, src, sizeof(h));
    if (h.magic != kNvmeLz4StreamMagic || h.version != kNvmeLz4StreamVersion || h.flags != 0u) return false;
    const uint32_t saved_crc = h.header_crc32c;
    h.header_crc32c = 0u;
    if (nvme_lz4_crc32c(&h, sizeof(h) - sizeof(h.header_crc32c)) != saved_crc) return false;
    if (h.num_blocks == 0u || h.num_blocks > kNvmeLz4MaxBlocks || h.block_size < 4096u) return false;
    const uint64_t meta_bytes = sizeof(NvmeLz4StreamHeader) +
                                static_cast<uint64_t>(h.num_blocks) * sizeof(NvmeLz4BlockDesc);
    if (meta_bytes > src_size) return false;
    h.header_crc32c = saved_crc;
    out_hdr = h;
    return true;
}

/// Strictly bounds-checked parallel streaming decompressor directly into one or more target sections.
/// Verifies header CRC32C, exact uncompressed length == sum(section sizes), optional body CRC32C,
/// every block descriptor offset/length, and every LZ4 block before returning true.
inline bool nvme_lz4_decompress_sections(
    const uint8_t* src,
    size_t src_size,
    const NvmeLz4MutSectionRef* sections,
    size_t n_sections,
    uint32_t max_threads = 0,
    std::string* err_out = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };

    NvmeLz4StreamHeader hdr{};
    if (!nvme_lz4_inspect_header(src, src_size, hdr)) {
        return fail("nvme_lz4_decompress: invalid or corrupted stream header");
    }

    uint64_t expected_total = 0;
    for (size_t si = 0; si < n_sections; ++si) {
        if (sections[si].size > 0u && sections[si].data == nullptr) {
            return fail("nvme_lz4_decompress: null destination section pointer");
        }
        if (sections[si].size > UINT64_MAX - expected_total) {
            return fail("nvme_lz4_decompress: section length overflow");
        }
        expected_total += sections[si].size;
    }
    if (hdr.uncompressed_bytes != expected_total) {
        return fail("nvme_lz4_decompress: uncompressed length mismatch");
    }

    const uint32_t n_blocks = hdr.num_blocks;
    const size_t body_base = sizeof(NvmeLz4StreamHeader) +
                             static_cast<size_t>(n_blocks) * sizeof(NvmeLz4BlockDesc);
    const size_t body_size = src_size - body_base;
    if (hdr.body_crc32c != 0u) {
        if (nvme_lz4_crc32c(src + body_base, body_size) != hdr.body_crc32c) {
            return fail("nvme_lz4_decompress: stream body CRC32C mismatch");
        }
    }

    struct DecodePlan {
        NvmeLz4BlockDesc desc{};
        uint64_t dst_abs_offset = 0;
        uint8_t* direct_dst = nullptr;  // non-null when block lies completely inside one destination section
    };

    // Build section prefix offsets to resolve direct pointers (zero extra copy for section-aligned blocks).
    std::vector<uint64_t> sec_starts(n_sections + 1u, 0ULL);
    for (size_t si = 0; si < n_sections; ++si) {
        sec_starts[si + 1u] = sec_starts[si] + sections[si].size;
    }

    std::vector<DecodePlan> plans(n_blocks);
    uint64_t running_raw = 0;
    size_t cur_sec = 0;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        NvmeLz4BlockDesc d{};
        std::memcpy(&d, src + sizeof(NvmeLz4StreamHeader) + static_cast<size_t>(bi) * sizeof(NvmeLz4BlockDesc),
                    sizeof(d));
        if (d.reserved != 0u || d.raw_bytes == 0u || d.raw_bytes > hdr.block_size) {
            return fail("nvme_lz4_decompress: invalid block descriptor fields");
        }
        if (d.filter > static_cast<uint8_t>(NvmeLz4Filter::Fp32ByteShuffle)) {
            return fail("nvme_lz4_decompress: unknown block filter");
        }
        if (static_cast<size_t>(d.data_offset) > body_size ||
            static_cast<size_t>(d.stored_bytes) > body_size - static_cast<size_t>(d.data_offset)) {
            return fail("nvme_lz4_decompress: block payload truncated past stream end");
        }
        if (d.raw_bytes > expected_total - running_raw) {
            return fail("nvme_lz4_decompress: cumulative block raw size exceeds header uncompressed_bytes");
        }

        while (cur_sec < n_sections && running_raw >= sec_starts[cur_sec + 1u]) ++cur_sec;
        uint8_t* direct_ptr = nullptr;
        if (cur_sec < n_sections &&
            running_raw >= sec_starts[cur_sec] &&
            running_raw + d.raw_bytes <= sec_starts[cur_sec + 1u]) {
            direct_ptr = sections[cur_sec].data + static_cast<size_t>(running_raw - sec_starts[cur_sec]);
        }

        plans[bi] = DecodePlan{d, running_raw, direct_ptr};
        running_raw += d.raw_bytes;
    }
    if (running_raw != expected_total) {
        return fail("nvme_lz4_decompress: block table raw sum does not match header uncompressed_bytes");
    }

    auto scatter_to_sections = [&](uint64_t abs_off, const uint8_t* buf, size_t len) noexcept {
        size_t rem = len;
        size_t boff = 0;
        uint64_t cur = abs_off;
        for (size_t si = 0; si < n_sections && rem > 0u; ++si) {
            if (cur >= sec_starts[si + 1u]) continue;
            const size_t local_off = static_cast<size_t>(cur - sec_starts[si]);
            const size_t avail = sections[si].size - local_off;
            const size_t take = std::min(rem, avail);
            if (take > 0u) {
                std::memcpy(sections[si].data + local_off, buf + boff, take);
                boff += take;
                cur += take;
                rem -= take;
            }
        }
    };

    std::atomic<bool> failed{false};
    const uint8_t* const body_ptr = src + body_base;

    auto decode_one = [&](uint32_t bi) {
        if (failed.load(std::memory_order_relaxed)) return;
        const DecodePlan& plan = plans[bi];
        const NvmeLz4BlockDesc& d = plan.desc;
        const uint8_t* const bsrc = body_ptr + d.data_offset;
        const uint32_t raw_n = d.raw_bytes;
        const uint32_t stored_n = d.stored_bytes;

        thread_local std::vector<uint8_t> tl_planes;
        thread_local std::vector<uint8_t> tl_stage;

        uint8_t* dst_blk = plan.direct_dst;
        if (dst_blk == nullptr) {
            if (tl_stage.size() < raw_n) tl_stage.resize(raw_n);
            dst_blk = tl_stage.data();
        }

        if (d.filter == static_cast<uint8_t>(NvmeLz4Filter::Fp32ByteShuffle)) {
            if (d.plane_mask == 0xFFu) {
                if (stored_n != raw_n) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                std::memcpy(dst_blk, bsrc, raw_n);
            } else {
                if ((d.plane_mask & ~0x0Fu) != 0u || raw_n < 128u) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                const uint32_t n_floats = raw_n / 4u;
                const uint32_t tail = raw_n & 3u;
                if (stored_n < 16u + tail) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                const uint32_t psz[4] = {
                    nvme_lz4_detail::load_u32_le(bsrc + 0),
                    nvme_lz4_detail::load_u32_le(bsrc + 4),
                    nvme_lz4_detail::load_u32_le(bsrc + 8),
                    nvme_lz4_detail::load_u32_le(bsrc + 12),
                };
                uint64_t check_sz = 16ULL + tail;
                for (uint32_t k = 0; k < 4u; ++k) check_sz += psz[k];
                if (check_sz != static_cast<uint64_t>(stored_n)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }

                const size_t need_planes = static_cast<size_t>(n_floats) * 4u;
                if (tl_planes.size() < need_planes) tl_planes.resize(need_planes);

                const uint8_t* plane_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                const uint8_t* sp = bsrc + 16u;
                for (uint32_t k = 0; k < 4u; ++k) {
                    const bool is_lz4 = (d.plane_mask & (1u << k)) != 0u;
                    if (!is_lz4) {
                        if (psz[k] != n_floats) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        // Zero-copy direct pointer into input stream for raw mantissa planes.
                        plane_ptrs[k] = sp;
                    } else {
                        uint8_t* scratch_k = tl_planes.data() + static_cast<size_t>(k) * n_floats;
                        if (!lz4_block_decompress_safe(sp, psz[k], scratch_k, n_floats)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        plane_ptrs[k] = scratch_k;
                    }
                    sp += psz[k];
                }

                fp32_byte_unshuffle(plane_ptrs[0], plane_ptrs[1], plane_ptrs[2], plane_ptrs[3],
                                    n_floats, dst_blk);
                if (tail > 0u) {
                    std::memcpy(dst_blk + static_cast<size_t>(n_floats) * 4u, sp, tail);
                }
            }
        } else {
            // NvmeLz4Filter::None
            if (d.plane_mask == 0u) {
                if (stored_n != raw_n) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                std::memcpy(dst_blk, bsrc, raw_n);
            } else if (d.plane_mask == 1u) {
                if (!lz4_block_decompress_safe(bsrc, stored_n, dst_blk, raw_n)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            } else {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }

        if (plan.direct_dst == nullptr) {
            scatter_to_sections(plan.dst_abs_offset, dst_blk, raw_n);
        }
    };

    const uint32_t eff_req_threads = (expected_total < size_t(512) * 1024u) ? 1u : max_threads;
    (void) nvme_lz4_detail::NvmeLz4WorkerPool::instance().parallel_for(
        n_blocks, eff_req_threads, decode_one);

    if (failed.load(std::memory_order_relaxed)) {
        return fail("nvme_lz4_decompress: corrupted or truncated LZ4 block payload");
    }
    return true;
}

/// Convenience single-buffer streaming decompressor with strict uncompressed-length verification.
inline bool nvme_lz4_decompress(
    const uint8_t* src,
    size_t src_size,
    uint8_t* dst,
    size_t expected_dst_size,
    uint32_t max_threads = 0,
    std::string* err_out = nullptr) {
    const NvmeLz4MutSectionRef sec{dst, expected_dst_size};
    return nvme_lz4_decompress_sections(src, src_size, &sec, 1, max_threads, err_out);
}

}  // namespace strata::core
