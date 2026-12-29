// src/agx/tests/agx_nvme_lz4_test.cpp - Offline CPU Parity, Fuzz, End-to-End NVMe Delta V2/V3
// O_DIRECT Rollback, TBW Endurance, and <15 ms 60 MiB Multi-Threaded Resume Benchmark Suite.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/nvme_delta_v2.hpp"
#include "strata/agx/nvme_lz4_stream.hpp"
#include "strata/agx/tbw_governor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Generate realistic 262K Qwen4-35B-A3B GDN FP32 recurrence state (~60 MiB = 30 layers x 32 heads x 128 x 128):
// - ~55% decayed sparse tails (exact zeros / decayed tiny rows)
// - ~45% active symmetrically signed FP32 values concentrated in narrow IEEE-754 exponent band [118..127]
//   with realistic spatial head correlation and mixed FP32 + BF16-originated residual channels.
std::vector<uint8_t> make_realistic_gdn_fp32(size_t n_bytes, uint32_t seed) {
    const size_t n_floats = n_bytes / sizeof(float);
    std::vector<uint8_t> buf(n_bytes, 0u);
    auto* f = reinterpret_cast<float*>(buf.data());
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_int_distribution<uint32_t> mant_dist(0u, 0x7FFFFFu);

    constexpr size_t kRowLen = 128;
    const size_t n_rows = n_floats / kRowLen;
    for (size_t row = 0; row < n_rows; ++row) {
        // Exponential decay across GDN recurrence channels: ~54% rows decayed to zero / near-zero.
        const float p = u01(rng);
        if (p < 0.54f) {
            // Decayed sparse row (exact zeros with occasional single surviving spike).
            if (p > 0.50f) {
                const size_t col = rng() % kRowLen;
                f[row * kRowLen + col] = (rng() & 1u ? 1.0f : -1.0f) * (0.01f + 0.25f * u01(rng));
            }
            continue;
        }
        // Active row: narrow head-correlated exponent band (biased exp 121..126 -> |x| in [0.0156, 2.0)).
        const uint32_t base_exp = 122u + (static_cast<uint32_t>(row) & 3u);
        const bool bf16_rounded_channel = ((row % 3u) == 0u);
        for (size_t col = 0; col < kRowLen; ++col) {
            if ((col & 7u) == 7u && u01(rng) < 0.25f) {
                f[row * kRowLen + col] = 0.0f;
                continue;
            }
            const uint32_t sign = (rng() & 1u) << 31;
            const int delta = static_cast<int>(rng() % 5u) - 2;
            const uint32_t exp = static_cast<uint32_t>(static_cast<int>(base_exp) + (delta == 0 ? 0 : (delta > 0 ? 1 : -1)));
            uint32_t mant = mant_dist(rng);
            if (bf16_rounded_channel) {
                mant &= 0x7F0000u;  // simulates BF16-originated state updates (exact zero lower 16 bits)
            }
            const uint32_t bits = sign | (exp << 23) | mant;
            std::memcpy(&f[row * kRowLen + col], &bits, sizeof(float));
        }
    }
    return buf;
}

// Generate 100% dense non-zero FP32 GDN state (0% zeros, full 23-bit random mantissas, narrow exponent band).
// Raw LZ4 cannot compress this at all (1.00x bypass), whereas AVX2 exponent-aligned byte-shuffle compresses Plane 0!
std::vector<uint8_t> make_dense_nonzero_gdn_fp32(size_t n_bytes, uint32_t seed) {
    const size_t n_floats = n_bytes / sizeof(float);
    std::vector<uint8_t> buf(n_bytes, 0u);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n_floats; ++i) {
        const uint32_t sign = (rng() & 1u) << 31;
        // Tight exponent distribution around 124 (0.125..0.5), symmetrically signed.
        const uint32_t r = rng();
        const uint32_t exp = ((r & 7u) < 5u) ? 124u : (((r & 7u) == 5u) ? 123u : 125u);
        const uint32_t mant = rng() & 0x7FFFFFu;
        const uint32_t bits = sign | (exp << 23) | mant;
        std::memcpy(buf.data() + i * 4u, &bits, 4u);
    }
    return buf;
}

// Generate realistic 400 KiB Q4_0 KV chunk (64 tokens x 10 QSA layers):
// 18-byte Q4_0 blocks (2-byte FP16 scale + 16-byte packed 4-bit nibbles centered around 0x88) with sparse/zero tails.
std::vector<uint8_t> make_realistic_q4_0_chunk(size_t chunk_bytes, uint32_t seed) {
    std::vector<uint8_t> buf(chunk_bytes, 0u);
    std::mt19937 rng(seed);
    constexpr size_t kQ4BlockBytes = 18u;
    const size_t n_blocks = chunk_bytes / kQ4BlockBytes;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* blk = buf.data() + b * kQ4BlockBytes;
        const uint32_t r = rng() % 100u;
        if (r < 35u) {
            // Sparse / masked / near-zero Q4_0 block (scale 0x0000 or tiny, nibbles 0x88).
            blk[0] = 0x00u;
            blk[1] = 0x00u;
            std::memset(blk + 2, 0x88u, 16u);
        } else if (r < 55u) {
            // Low-variance KV head block: clustered FP16 scale + narrow {7,8,9} nibbles.
            blk[0] = 0x00u;
            blk[1] = static_cast<uint8_t>(0x2Cu + (b & 3u));
            for (size_t k = 0; k < 16u; ++k) {
                const uint8_t lo = static_cast<uint8_t>(7u + (rng() % 3u));
                const uint8_t hi = static_cast<uint8_t>(7u + (rng() % 3u));
                blk[2 + k] = static_cast<uint8_t>((hi << 4) | lo);
            }
        } else {
            // Active quantized KV block: clustered FP16 scale + full 4-bit nibble spread.
            blk[0] = static_cast<uint8_t>(rng() & 0xF0u);
            blk[1] = static_cast<uint8_t>(0x30u + (rng() & 7u));
            for (size_t k = 0; k < 16u; ++k) {
                blk[2 + k] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        }
    }
    return buf;
}

// Generate cryptographically-mixed incompressible PRNG bytes (SplitMix64).
std::vector<uint8_t> make_incompressible_random(size_t n_bytes, uint64_t seed) {
    std::vector<uint8_t> buf(n_bytes);
    uint64_t state = seed;
    size_t i = 0;
    while (i + 8 <= n_bytes) {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        std::memcpy(buf.data() + i, &z, 8);
        i += 8;
    }
    while (i < n_bytes) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        buf[i++] = static_cast<uint8_t>(state >> 56);
    }
    return buf;
}

// =================================================================================================
// Suite 1: Hardware SSE4.2 vs Software Castagnoli CRC32C Parity
// =================================================================================================
void test_crc32c_hw_vs_sw_parity() {
    const auto data = make_incompressible_random(65537, 0x123456789ABCDEF0ULL);
    const size_t lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 127, 255, 4096, 65537};
    for (size_t n : lens) {
        const uint32_t sw = strata::core::nvme_lz4_detail::crc32c_sw_update(0u, data.data(), n);
        const uint32_t fast = strata::core::nvme_lz4_crc32c(data.data(), n);
        CHECK(sw == fast, "CRC32C fast path bit-identical to Castagnoli SW table");
    }
    // Incremental multi-chunk update parity across misaligned boundaries.
    uint32_t sw_inc = 0u, hw_inc = 0u;
    const size_t steps[] = {1, 3, 7, 13, 29, 64, 511, 4096, 12345};
    size_t off = 0;
    for (size_t st : steps) {
        sw_inc = strata::core::nvme_lz4_detail::crc32c_sw_update(sw_inc, data.data() + off, st);
        hw_inc = strata::core::nvme_lz4_crc32c_update(hw_inc, data.data() + off, st);
        off += st;
    }
    const uint32_t one_shot = strata::core::nvme_lz4_detail::crc32c_sw_update(0u, data.data(), off);
    CHECK(sw_inc == one_shot && hw_inc == one_shot, "CRC32C incremental update bit-identical to one-shot");
    std::printf("[PASS] Suite 1: Hardware SSE4.2 vs SW Castagnoli CRC32C parity\n");
}

// =================================================================================================
// Suite 2: AVX2 vs Scalar 4-Lane FP32 Byte-Plane Shuffle Parity & IEEE-754 Edge Cases
// =================================================================================================
void test_avx2_byte_shuffle_parity() {
    std::printf("[INFO] Runtime AVX2 available: %s\n", strata::core::nvme_lz4_avx2_available() ? "YES" : "NO (scalar)");

    // Exhaustive special IEEE-754 bit patterns (+0, -0, subnormals, Inf, qNaN, sNaN, sign flips).
    const std::vector<uint32_t> special_u32 = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu,
        0x00800000u, 0x80800000u, 0x3F800000u, 0xBF800000u, 0x3F000000u, 0xBF000000u,
        0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00001u, 0xFFC0DEADu,
        0x7F800001u, 0xFFFFFFFFu, 0x3E123456u, 0xBE123456u, 0x3E654321u, 0xBE654321u,
    };
    const size_t test_counts[] = {0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4097, 65536};
    std::mt19937 rng(0xA5A55A5Au);

    for (size_t n : test_counts) {
        std::vector<uint8_t> src(n * 4u);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t v = (i < special_u32.size()) ? special_u32[i] : rng();
            std::memcpy(src.data() + i * 4u, &v, 4u);
        }
        std::vector<uint8_t> sc0(n), sc1(n), sc2(n), sc3(n);
        std::vector<uint8_t> av0(n), av1(n), av2(n), av3(n);
        strata::core::nvme_lz4_detail::fp32_byte_shuffle_scalar(src.data(), n, sc0.data(), sc1.data(), sc2.data(), sc3.data());
        strata::core::fp32_byte_shuffle(src.data(), n, av0.data(), av1.data(), av2.data(), av3.data());
        CHECK(sc0 == av0 && sc1 == av1 && sc2 == av2 && sc3 == av3,
              "AVX2 byte-shuffle planes bit-identical to scalar reference");

        // Verify sign-invariant exponent grouping: +1.0f (0x3F800000) and -1.0f (0xBF800000) BOTH map to Plane 0 == 127!
        if (n >= 10) {
            CHECK(av0[8] == 127u && av0[9] == 127u, "sign-invariant exponent grouping (+1.0f and -1.0f -> Plane 0 == 127)");
        }

        std::vector<uint8_t> dst_sc(n * 4u, 0xCCu), dst_av(n * 4u, 0xDDu);
        strata::core::nvme_lz4_detail::fp32_byte_unshuffle_scalar(sc0.data(), sc1.data(), sc2.data(), sc3.data(), n, dst_sc.data());
        strata::core::fp32_byte_unshuffle(av0.data(), av1.data(), av2.data(), av3.data(), n, dst_av.data());
        CHECK(dst_sc == src && dst_av == src, "AVX2 and scalar byte-unshuffle bit-exact lossless roundtrip");
    }

    // Odd non-multiple-of-4 byte lengths through streaming compressor/decompressor.
    for (size_t odd_len : {513u, 514u, 515u, 4097u, 4098u, 4099u, 262145u, 262147u}) {
        std::vector<uint8_t> raw(odd_len, 0u);
        for (size_t i = 0; i + 4 <= odd_len; i += 4) {
            const float v = (i % 16 == 0) ? 0.0f : (0.25f * static_cast<float>((i / 4) % 7 + 1));
            std::memcpy(raw.data() + i, &v, 4);
        }
        for (size_t i = (odd_len & ~size_t(3)); i < odd_len; ++i) raw[i] = static_cast<uint8_t>(0xA0u + (i & 3u));
        std::vector<uint8_t> comp;
        const auto cr = strata::core::nvme_lz4_compress(raw.data(), raw.size(), comp, strata::core::NvmeLz4Filter::Fp32ByteShuffle);
        CHECK(cr.ok && !cr.bypassed, "odd-length FP32 buffer compresses cleanly");
        std::vector<uint8_t> dec(odd_len, 0xEEu);
        std::string derr;
        CHECK(strata::core::nvme_lz4_decompress(comp.data(), comp.size(), dec.data(), dec.size(), 0, &derr),
              ("odd-length FP32 decompress ok: " + derr).c_str());
        CHECK(dec == raw, "odd-length FP32 roundtrip bit-exact including tail bytes");
    }

    std::printf("[PASS] Suite 2: AVX2 vs scalar 4-lane FP32 byte-plane shuffle parity\n");
}

// =================================================================================================
// Suite 3: RFC LZ4 Block Codec Interop + Hostile Truncated/Corrupted Bounds-Safety Fuzz
// =================================================================================================
void test_lz4_rfc_interop_and_hostile_bounds() {
    // 3a. RLE overlapping offsets {1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 1024, 65535} + long matches > 1000B.
    const size_t periods[] = {1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 63, 257, 1024};
    for (size_t per : periods) {
        std::vector<uint8_t> src(4096);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i % per) * 37u + 13u);
        std::vector<uint8_t> comp(strata::core::lz4_block_compress_bound(src.size()));
        const size_t csz = strata::core::lz4_block_compress(src.data(), src.size(), comp.data(), comp.size());
        CHECK(csz > 0 && csz < src.size(), "periodic pattern compresses well");

        std::vector<uint8_t> dec1(src.size(), 0xAAu);
        CHECK(strata::core::lz4_block_decompress_safe(comp.data(), csz, dec1.data(), dec1.size()),
              "lz4_block_decompress_safe roundtrips periodic pattern");
        CHECK(dec1 == src, "periodic pattern bit-exact");

        // Cross-check RFC wire compatibility with existing gdn_detail::lz4_decompress_block!
        std::vector<uint8_t> dec2(src.size(), 0xBBu);
        CHECK(strata::core::gdn_detail::lz4_decompress_block(comp.data(), csz, dec2.data(), dec2.size()),
              "RFC LZ4 block interop with gdn_detail::lz4_decompress_block");
        CHECK(dec2 == src, "RFC LZ4 cross-decompressor bit-exact");
    }

    // 3b. Every single truncation prefix [0 .. csz - 1] and trailing garbage byte MUST fail cleanly!
    {
        auto src = make_realistic_gdn_fp32(16384, 777u);
        std::vector<uint8_t> comp(strata::core::lz4_block_compress_bound(src.size()));
        const size_t csz = strata::core::lz4_block_compress(src.data(), src.size(), comp.data(), comp.size());
        CHECK(csz > 16, "16 KiB test block compressed");
        std::vector<uint8_t> dec(src.size());
        for (size_t trunc = 0; trunc < csz; ++trunc) {
            CHECK(!strata::core::lz4_block_decompress_safe(comp.data(), trunc, dec.data(), dec.size()),
                  "truncated LZ4 block rejected");
        }
        std::vector<uint8_t> with_trailing(comp.begin(), comp.begin() + static_cast<std::ptrdiff_t>(csz));
        with_trailing.push_back(0x00u);
        CHECK(!strata::core::lz4_block_decompress_safe(with_trailing.data(), with_trailing.size(), dec.data(), dec.size()),
              "LZ4 block with trailing garbage byte rejected");
        // Wrong output length (+/- 1 byte) MUST fail!
        CHECK(!strata::core::lz4_block_decompress_safe(comp.data(), csz, dec.data(), src.size() - 1),
              "LZ4 block rejects dst_size - 1");
        std::vector<uint8_t> bigger(src.size() + 1);
        CHECK(!strata::core::lz4_block_decompress_safe(comp.data(), csz, bigger.data(), bigger.size()),
              "LZ4 block rejects dst_size + 1");
    }

    // 3c. Explicitly crafted hostile LZ4 attacks (offset==0, offset>written, 0xFF length bombs).
    {
        std::vector<uint8_t> out(256);
        // offset == 0 attack: 4 literals ("ABCD"), offset = 0x0000
        const uint8_t bad_off0[] = {0x40u, 'A', 'B', 'C', 'D', 0x00u, 0x00u};
        CHECK(!strata::core::lz4_block_decompress_safe(bad_off0, sizeof(bad_off0), out.data(), out.size()),
              "rejects offset == 0");

        // offset > op - dst attack: 4 literals, offset = 5 (> 4 bytes written!)
        const uint8_t bad_oob_off[] = {0x40u, 'A', 'B', 'C', 'D', 0x05u, 0x00u};
        CHECK(!strata::core::lz4_block_decompress_safe(bad_oob_off, sizeof(bad_oob_off), out.data(), out.size()),
              "rejects offset > written bytes (underflow guard)");

        // Truncated 1-byte offset
        const uint8_t bad_trunc_off[] = {0x40u, 'A', 'B', 'C', 'D', 0x01u};
        CHECK(!strata::core::lz4_block_decompress_safe(bad_trunc_off, sizeof(bad_trunc_off), out.data(), out.size()),
              "rejects 1-byte truncated match offset");

        // Unterminated 0xFF extended literal length bomb
        std::vector<uint8_t> lit_bomb(64, 0xFFu);
        lit_bomb[0] = 0xF0u;
        CHECK(!strata::core::lz4_block_decompress_safe(lit_bomb.data(), lit_bomb.size(), out.data(), out.size()),
              "rejects extended literal-length 0xFF bomb");

        // Unterminated 0xFF extended match length bomb
        std::vector<uint8_t> match_bomb(64, 0xFFu);
        match_bomb[0] = 0x1Fu;  // 1 literal, 15+4+... match
        match_bomb[1] = 'X';
        match_bomb[2] = 0x01u;
        match_bomb[3] = 0x00u;
        CHECK(!strata::core::lz4_block_decompress_safe(match_bomb.data(), match_bomb.size(), out.data(), out.size()),
              "rejects extended match-length 0xFF bomb");
    }

    // 3d. Hostile streaming container ("NLV1") mutation & fuzz battery (2,000 cases).
    {
        auto raw = make_realistic_gdn_fp32(16384, 999u);
        std::vector<uint8_t> stream;
        const auto cr = strata::core::nvme_lz4_compress(raw.data(), raw.size(), stream,
                                                        strata::core::NvmeLz4Filter::Fp32ByteShuffle,
                                                        strata::core::kNvmeLz4DefaultBlockBytes, 1, 92, true);
        CHECK(cr.ok && !cr.bypassed, "stream created for hostile fuzz");

        std::vector<uint8_t> out(raw.size());
        std::string err;
        // Truncate stream at header, block table, and body boundaries.
        for (size_t cut : {size_t(0), size_t(15), size_t(31), size_t(32), size_t(47), stream.size() / 2, stream.size() - 1}) {
            CHECK(!strata::core::nvme_lz4_decompress(stream.data(), cut, out.data(), out.size(), 1, &err),
                  "truncated NLV1 stream rejected");
        }
        // Wrong expected uncompressed size rejected!
        CHECK(!strata::core::nvme_lz4_decompress(stream.data(), stream.size(), out.data(), out.size() - 4, 1, &err),
              "NLV1 stream rejects mismatched expected uncompressed length");

        // Corrupted block descriptor (even with re-signed header CRC and body_crc=0!)
        {
            std::vector<uint8_t> evil = stream;
            strata::core::NvmeLz4StreamHeader h{};
            std::memcpy(&h, evil.data(), sizeof(h));
            h.body_crc32c = 0u;
            h.header_crc32c = 0u;
            h.header_crc32c = strata::core::nvme_lz4_crc32c(&h, sizeof(h) - 4u);
            std::memcpy(evil.data(), &h, sizeof(h));
            // Flip plane_mask to invalid 0x30
            evil[sizeof(strata::core::NvmeLz4StreamHeader) + offsetof(strata::core::NvmeLz4BlockDesc, plane_mask)] = 0x30u;
            CHECK(!strata::core::nvme_lz4_decompress(evil.data(), evil.size(), out.data(), out.size(), 1, &err),
                  "NLV1 stream rejects invalid plane_mask");

            // Out-of-bounds stored_bytes
            evil = stream;
            std::memcpy(evil.data(), &h, sizeof(h));
            uint32_t huge = 0x7FFFFFFFu;
            std::memcpy(evil.data() + sizeof(strata::core::NvmeLz4StreamHeader) +
                            offsetof(strata::core::NvmeLz4BlockDesc, stored_bytes),
                        &huge, 4u);
            CHECK(!strata::core::nvme_lz4_decompress(evil.data(), evil.size(), out.data(), out.size(), 1, &err),
                  "NLV1 stream rejects OOB block stored_bytes");
        }

        // 2,000 random single- and multi-byte corruptions across raw block & NLV1 stream.
        std::mt19937 rng(0xBADF00Du);
        for (int iter = 0; iter < 2000; ++iter) {
            std::vector<uint8_t> fuzz(64 + (rng() % 256u));
            for (auto& b : fuzz) b = static_cast<uint8_t>(rng() & 0xFFu);
            (void) strata::core::lz4_block_decompress_safe(fuzz.data(), fuzz.size(), out.data(), 256);
            (void) strata::core::nvme_lz4_decompress(fuzz.data(), fuzz.size(), out.data(), out.size(), 1, &err);
        }
    }

    std::printf("[PASS] Suite 3: RFC LZ4 interop + hostile/truncated bounds-safety fuzz (2000+ cases)\n");
}

// =================================================================================================
// Suite 4: Realistic 60 MiB FP32 GDN State Compression Ratio & Multi-Threaded < 15 ms Resume Bench
// =================================================================================================
void test_60mib_gdn_ratio_and_throughput() {
    constexpr size_t k60MiB = size_t(60) << 20;  // 62,914,560 bytes (30 GDN layers x 2 MiB)

    // Workload A: Realistic 262K FP32 GDN state (exponent-concentrated + sparse decayed tails).
    const auto gdn_sparse = make_realistic_gdn_fp32(k60MiB, 20261225u);

    // Baseline comparison: Raw LZ4 (Filter::None) vs AVX2 Byte-Plane Shuffle + LZ4 (Filter::Fp32ByteShuffle).
    std::vector<uint8_t> comp_raw_lz4;
    const auto cr_raw = strata::core::nvme_lz4_compress(
        gdn_sparse.data(), gdn_sparse.size(), comp_raw_lz4,
        strata::core::NvmeLz4Filter::None, strata::core::kNvmeLz4DefaultBlockBytes, 0, 100);

    std::vector<uint8_t> comp_shuf_lz4;
    // Warmup + measure compression (auto multi-threaded).
    auto cr_shuf = strata::core::nvme_lz4_compress(
        gdn_sparse.data(), gdn_sparse.size(), comp_shuf_lz4,
        strata::core::NvmeLz4Filter::Fp32ByteShuffle, strata::core::kNvmeLz4DefaultBlockBytes, 0, 92);
    CHECK(cr_shuf.ok && !cr_shuf.bypassed, "60 MiB realistic GDN compresses without bypass");

    const double ratio_raw_lz4 = cr_raw.bypassed ? 1.0 : (double(k60MiB) / double(comp_raw_lz4.size()));
    const double ratio_shuf_lz4 = double(k60MiB) / double(comp_shuf_lz4.size());
    CHECK(ratio_shuf_lz4 >= 1.80, "60 MiB realistic GDN AVX2 shuffle+LZ4 compression ratio >= 1.8x");
    CHECK(ratio_shuf_lz4 > ratio_raw_lz4, "AVX2 FP32 byte-shuffle improves ratio over raw LZ4");

    // Verify 100% bit-exact roundtrip!
    std::vector<uint8_t> dec_buf(k60MiB, 0u);
    std::string derr;
    CHECK(strata::core::nvme_lz4_decompress(comp_shuf_lz4.data(), comp_shuf_lz4.size(),
                                            dec_buf.data(), dec_buf.size(), 0, &derr),
          ("60 MiB GDN decompress ok: " + derr).c_str());
    CHECK(std::memcmp(dec_buf.data(), gdn_sparse.data(), k60MiB) == 0,
          "60 MiB GDN AVX2 shuffle+LZ4 bit-exact roundtrip");

    // Benchmark 1T, 4T, and Auto (8T) compress & decompress over 7 timed runs (median reported).
    auto bench_threads = [&](uint32_t threads, double& comp_ms_med, double& dec_ms_med) {
        std::vector<double> ct, dt;
        constexpr int kRuns = 7;
        for (int r = 0; r < kRuns; ++r) {
            std::vector<uint8_t> tmp;
            const auto t0 = Clock::now();
            const auto res = strata::core::nvme_lz4_compress(
                gdn_sparse.data(), gdn_sparse.size(), tmp,
                strata::core::NvmeLz4Filter::Fp32ByteShuffle, strata::core::kNvmeLz4DefaultBlockBytes, threads, 92);
            const auto t1 = Clock::now();
            CHECK(res.ok && !res.bypassed, "bench compress ok");

            const auto t2 = Clock::now();
            const bool dok = strata::core::nvme_lz4_decompress(
                tmp.data(), tmp.size(), dec_buf.data(), dec_buf.size(), threads, &derr);
            const auto t3 = Clock::now();
            CHECK(dok, "bench decompress ok");
            ct.push_back(elapsed_ms(t0, t1));
            dt.push_back(elapsed_ms(t2, t3));
        }
        std::sort(ct.begin(), ct.end());
        std::sort(dt.begin(), dt.end());
        comp_ms_med = ct[kRuns / 2];
        dec_ms_med = dt[kRuns / 2];
    };

    double c1 = 0, d1 = 0, c4 = 0, d4 = 0, c8 = 0, d8 = 0;
    bench_threads(1, c1, d1);
    bench_threads(4, c4, d4);
    bench_threads(0, c8, d8);

    const double gb_60mib = double(k60MiB) / 1e9;
    std::printf("[BENCH] 60 MiB GDN FP32 (realistic sparse+exp-concentrated):\n");
    std::printf("        Raw LZ4 (no shuffle):   %zu B -> %zu B (ratio = %.3fx)\n",
                k60MiB, comp_raw_lz4.size(), ratio_raw_lz4);
    std::printf("        AVX2 Byte-Shuffle+LZ4:  %zu B -> %zu B (ratio = %.3fx, saved %.1f%%)\n",
                k60MiB, comp_shuf_lz4.size(), ratio_shuf_lz4,
                100.0 * (1.0 - double(comp_shuf_lz4.size()) / double(k60MiB)));
    std::printf("        1-Thread: compress=%.2f ms (%.2f GB/s), decompress=%.2f ms (%.2f GB/s)\n",
                c1, gb_60mib / (c1 * 1e-3), d1, gb_60mib / (d1 * 1e-3));
    std::printf("        4-Thread: compress=%.2f ms (%.2f GB/s), decompress=%.2f ms (%.2f GB/s)\n",
                c4, gb_60mib / (c4 * 1e-3), d4, gb_60mib / (d4 * 1e-3));
    std::printf("        Auto (%uT): compress=%.2f ms (%.2f GB/s), decompress=%.2f ms (%.2f GB/s)\n",
                cr_shuf.threads_used, c8, gb_60mib / (c8 * 1e-3), d8, gb_60mib / (d8 * 1e-3));

    CHECK(d8 < 15.0, "60 MiB multi-threaded AVX2 shuffle+LZ4 decompression < 15.0 ms target");

    // Workload B: 100% Dense Non-Zero FP32 (0% zeros, full 23-bit mantissas, narrow exponent band).
    {
        const auto gdn_dense = make_dense_nonzero_gdn_fp32(k60MiB, 1337u);
        std::vector<uint8_t> c_raw, c_shuf;
        const auto r_raw = strata::core::nvme_lz4_compress(
            gdn_dense.data(), gdn_dense.size(), c_raw, strata::core::NvmeLz4Filter::None,
            strata::core::kNvmeLz4DefaultBlockBytes, 0, 92);
        const auto r_shuf = strata::core::nvme_lz4_compress(
            gdn_dense.data(), gdn_dense.size(), c_shuf, strata::core::NvmeLz4Filter::Fp32ByteShuffle,
            strata::core::kNvmeLz4DefaultBlockBytes, 0, 92);
        CHECK(r_raw.ok && r_raw.bypassed, "dense 0%-zero FP32 bypasses raw LZ4 (0% expansion)");
        CHECK(r_shuf.ok && !r_shuf.bypassed, "dense 0%-zero FP32 still compresses via AVX2 exponent-aligned shuffle!");
        const auto t0 = Clock::now();
        CHECK(strata::core::nvme_lz4_decompress(c_shuf.data(), c_shuf.size(), dec_buf.data(), dec_buf.size(), 0, &derr),
              "dense FP32 decompress ok");
        const auto t1 = Clock::now();
        CHECK(std::memcmp(dec_buf.data(), gdn_dense.data(), k60MiB) == 0, "dense FP32 bit-exact roundtrip");
        const double ratio_dense = double(k60MiB) / double(c_shuf.size());
        const double d_dense = elapsed_ms(t0, t1);
        std::printf("[BENCH] 60 MiB Dense 0%%-Zero FP32 (raw LZ4=bypass 1.000x): AVX2 Shuffle+LZ4 -> %zu B (ratio=%.3fx), decompress=%.2f ms (%.2f GB/s)\n",
                    c_shuf.size(), ratio_dense, d_dense, gb_60mib / (d_dense * 1e-3));
        CHECK(ratio_dense >= 1.09 && d_dense < 15.0, "dense 0%-zero FP32 >=1.09x ratio (vs 1.00x raw LZ4) and <15 ms decompress");
    }

    std::printf("[PASS] Suite 4: 60 MiB GDN FP32 compression ratio & < 15 ms multi-threaded resume\n");
}

// =================================================================================================
// Suite 5: Q4_0 KV Chunks & Incompressible Random Auto-Bypass (0% Worst-Case Expansion)
// =================================================================================================
void test_q4_0_and_incompressible_bypass() {
    // 5a. Realistic Q4_0 KV chunks (10 x 400 KiB = 4,096,000 B).
    constexpr size_t kQsaChunk = strata::core::kDeltaV2QsaChunkBytesQ4;  // 409,600 B = 400 KiB
    constexpr size_t kNumChunks = 10;
    std::vector<uint8_t> q4_batch(kQsaChunk * kNumChunks);
    for (size_t i = 0; i < kNumChunks; ++i) {
        auto c = make_realistic_q4_0_chunk(kQsaChunk, static_cast<uint32_t>(5000 + i));
        std::memcpy(q4_batch.data() + i * kQsaChunk, c.data(), kQsaChunk);
    }
    std::vector<uint8_t> comp_q4;
    const auto cr_q4 = strata::core::nvme_lz4_compress(
        q4_batch.data(), q4_batch.size(), comp_q4, strata::core::NvmeLz4Filter::None);
    CHECK(cr_q4.ok && !cr_q4.bypassed, "realistic Q4_0 KV batch compresses cleanly");
    std::vector<uint8_t> dec_q4(q4_batch.size(), 0u);
    std::string derr;
    CHECK(strata::core::nvme_lz4_decompress(comp_q4.data(), comp_q4.size(), dec_q4.data(), dec_q4.size(), 0, &derr),
          ("Q4_0 KV batch decompress ok: " + derr).c_str());
    CHECK(dec_q4 == q4_batch, "Q4_0 KV batch bit-exact roundtrip");
    const double q4_ratio = double(q4_batch.size()) / double(comp_q4.size());
    std::printf("[BENCH] Q4_0 KV Batch (10 x 400 KiB = %zu B): -> %zu B (ratio = %.3fx)\n",
                q4_batch.size(), comp_q4.size(), q4_ratio);
    CHECK(q4_ratio >= 1.35, "Q4_0 sparse KV batch ratio >= 1.35x");

    // 5b. Pure incompressible random data -> MUST auto-bypass (>= 92%) with 0% expansion!
    const auto rnd = make_incompressible_random(size_t(4) << 20, 0xCAFEBABE12345678ULL);
    for (auto filt : {strata::core::NvmeLz4Filter::None, strata::core::NvmeLz4Filter::Fp32ByteShuffle}) {
        std::vector<uint8_t> out;
        const auto cr = strata::core::nvme_lz4_compress(rnd.data(), rnd.size(), out, filt);
        CHECK(cr.ok && cr.bypassed && out.empty() && cr.compressed_bytes == rnd.size(),
              "incompressible random payload cleanly auto-bypasses with 0% expansion");
    }

    std::printf("[PASS] Suite 5: Q4_0 KV chunks & incompressible random 0%% expansion auto-bypass\n");
}

// =================================================================================================
// Suite 6: End-to-End NVMe Delta V2/V3 O_DIRECT Roundtrip, Mixed Ping-Pong Compatibility,
//          default=0 Untouched Invariant, Torn-Slot Rollback, & TbwWriteGovernor Accounting
// =================================================================================================
void test_nvme_delta_v2_e2e_and_tbw() {
#if defined(_WIN32)
    std::printf("[SKIP] Suite 6 requires POSIX O_DIRECT\n");
    return;
#else
    const std::filesystem::path root = std::filesystem::exists("/var/tmp")
        ? (std::filesystem::path("/var/tmp") / ("strata_agx_nvme_lz4_" + std::to_string(::getpid())))
        : (std::filesystem::temp_directory_path() / ("strata_agx_nvme_lz4_" + std::to_string(::getpid())));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);

    const std::string lock_path = (root / ".shard.lock").string();
    std::array<uint8_t, 32> skey{};
    for (size_t i = 0; i < 32; ++i) skey[i] = static_cast<uint8_t>(0x30 + i);
    constexpr uint64_t kModelFp = 0xAA11BB22CC33DD44ULL;
    constexpr uint64_t kConfigFp = 0x5566778899AABBCCULL;

    // ---- 6a. default=0 Untouched Invariant & Mixed Ping-Pong Slot Compatibility (Slot 1 raw <-> Slot 0 LZ4) ----
    {
        unsetenv("STRATA_NVME_LZ4");
        CHECK(!strata::core::nvme_lz4_enabled(), "STRATA_NVME_LZ4 defaults to OFF (0)");

        const std::string pfx = (root / "mixed_pingpong").string();
        const auto gdn_turn1 = make_realistic_gdn_fp32(size_t(4) << 20, 101u);
        const auto gdn_turn2 = make_realistic_gdn_fp32(size_t(60) << 20, 202u);
        std::vector<uint8_t> idx1(16384, 0x5Au), qtail1(4096, 0xA5u);
        std::vector<int32_t> toks1(4096), toks2(262144);
        for (size_t i = 0; i < toks1.size(); ++i) toks1[i] = static_cast<int32_t>(100 + (i % 50000));
        for (size_t i = 0; i < toks2.size(); ++i) toks2[i] = static_cast<int32_t>(100 + (i % 50000));

        // Turn 1 (commit_seq=1 -> Slot 1): STRATA_NVME_LZ4 UNSET -> legacy uncompressed!
        strata::core::DeltaV2CommitRequest r1{};
        r1.base_path_prefix = pfx;
        r1.shard_lock_path = lock_path;
        r1.commit_seq = 1;
        r1.t_leaf = toks1.size();
        r1.qsa_chunk_bytes = strata::core::kDeltaV2QsaChunkBytesQ4;
        r1.slot_bytes = strata::core::kDeltaV2PingPongSlotDef;  // 68 MiB
        r1.model_fp = kModelFp;
        r1.config_fp = kConfigFp;
        r1.session_key = skey;
        r1.gdn_mode = strata::core::GdnCompressMode::None;
        r1.gdn_payload = gdn_turn1.data();
        r1.gdn_payload_bytes = gdn_turn1.size();
        r1.idx_tail = idx1.data();
        r1.idx_tail_bytes = idx1.size();
        r1.qsa_tail = qtail1.data();
        r1.qsa_tail_bytes = qtail1.size();
        r1.token_ids = toks1.data();
        r1.token_count = toks1.size();
        const auto c1 = strata::core::nvme_delta_v2_commit(r1);
        const uint64_t raw1_total = gdn_turn1.size() + idx1.size() + qtail1.size() + toks1.size() * sizeof(int32_t);
        CHECK(c1.ok && !c1.gdn_lz4_compressed &&
              c1.bytes_written_gdn == strata::core::kDeltaV2SlotHeaderBytes + strata::core::delta_v2_detail::align_up_4k(raw1_total),
              "default=0 Turn 1 writes exact legacy uncompressed slot");

        // Probe Turn 1 header: confirm slot_flags == 0!
        strata::core::PingPongGdnSlotHeader ph1{};
        std::string perr;
        CHECK(strata::core::nvme_delta_v2_probe(pfx, kModelFp, kConfigFp, &skey, ph1, perr, r1.slot_bytes, lock_path),
              "probe uncompressed Turn 1 ok");
        CHECK(ph1.slot_flags == 0u && ph1.total_payload_bytes == raw1_total,
              "default=0 Turn 1 header has slot_flags == 0");

        // Turn 2 (commit_seq=2 -> Slot 0): Enable STRATA_NVME_LZ4=1 on 60 MiB GDN + 262K tokens!
        setenv("STRATA_NVME_LZ4", "1", 1);
        CHECK(strata::core::nvme_lz4_enabled(), "STRATA_NVME_LZ4=1 enabled");

        strata::core::DeltaV2CommitRequest r2 = r1;
        r2.commit_seq = 2;
        r2.t_leaf = toks2.size();
        r2.gdn_payload = gdn_turn2.data();
        r2.gdn_payload_bytes = gdn_turn2.size();
        r2.token_ids = toks2.data();
        r2.token_count = toks2.size();
        const auto c2 = strata::core::nvme_delta_v2_commit(r2);
        const uint64_t raw2_total = gdn_turn2.size() + idx1.size() + qtail1.size() + toks2.size() * sizeof(int32_t);
        CHECK(c2.ok && c2.gdn_lz4_compressed, ("STRATA_NVME_LZ4=1 Turn 2 commit ok: " + c2.error).c_str());
        CHECK((c2.bytes_written_gdn % strata::core::kDeltaV2AlignBytes) == 0u,
              "compressed Ping-Pong slot write stays 4 KiB O_DIRECT aligned");
        const double slot_ratio = double(raw2_total) / double(c2.bytes_written_gdn);
        CHECK(slot_ratio >= 1.80, "60 MiB GDN + 262K tokens on-disk slot compression ratio >= 1.8x");

        // Probe Turn 2 header: confirm kFlagLz4Compressed set!
        strata::core::PingPongGdnSlotHeader ph2{};
        CHECK(strata::core::nvme_delta_v2_probe(pfx, kModelFp, kConfigFp, &skey, ph2, perr, r2.slot_bytes, lock_path),
              "probe compressed Turn 2 ok");
        CHECK((ph2.slot_flags & strata::core::kFlagLz4Compressed) != 0u &&
              (ph2.slot_flags & strata::core::kFlagLz4Fp32Shuffle) != 0u &&
              ph2.gdn_payload_bytes == gdn_turn2.size() &&
              ph2.total_payload_bytes == c2.gdn_compressed_bytes,
              "compressed slot header carries kFlagLz4Compressed + exact uncompressed & compressed lengths");

        // Restore Turn 2 (60 MiB GDN + 262K tokens) and verify bit-exactness + full end-to-end resume latency!
        const auto tr0 = Clock::now();
        const auto rr2 = strata::core::nvme_delta_v2_restore(pfx, kModelFp, kConfigFp, &skey, r2.slot_bytes, nullptr, lock_path);
        const auto tr1 = Clock::now();
        const double resume_ms = elapsed_ms(tr0, tr1);
        CHECK(rr2.ok && !rr2.rolled_back_to_prev_slot && rr2.gdn_lz4_compressed && rr2.commit_seq == 2,
              ("compressed Turn 2 restore ok: " + rr2.error).c_str());
        CHECK(rr2.gdn_payload == gdn_turn2 && rr2.idx_tail == idx1 &&
              rr2.qsa_tail == qtail1 && rr2.token_ids == toks2,
              "60 MiB GDN + 262K tokens end-to-end NVMe Delta V2 restore is bit-exact!");
        std::printf("[BENCH] End-to-End 262K Slot (60 MiB GDN + 262K tok, O_DIRECT=%d): raw=%llu B -> disk=%llu B (%.3fx), full restore=%.2f ms\n",
                    rr2.used_direct ? 1 : 0,
                    static_cast<unsigned long long>(raw2_total),
                    static_cast<unsigned long long>(c2.bytes_written_gdn),
                    slot_ratio, resume_ms);

        // Corrupt Slot 0 (compressed commit_seq=2) payload byte -> MUST catch CRC32C and roll back to Slot 1 (uncompressed commit_seq=1)!
        const std::string gdn_path = pfx + ".gdn.slots";
        {
            int fd = ::open(gdn_path.c_str(), O_RDWR);
            CHECK(fd >= 0, "open gdn.slots to corrupt compressed Slot 0");
            if (fd >= 0) {
                uint8_t byte0 = 0;
                CHECK(::pread(fd, &byte0, 1, strata::core::kDeltaV2SlotHeaderBytes + 64) == 1, "read Slot 0 payload byte");
                byte0 ^= 0x55u;
                CHECK(::pwrite(fd, &byte0, 1, strata::core::kDeltaV2SlotHeaderBytes + 64) == 1, "flip Slot 0 payload byte");
                ::close(fd);
            }
        }
        const auto rb_crc = strata::core::nvme_delta_v2_restore(pfx, kModelFp, kConfigFp, &skey, r2.slot_bytes, nullptr, lock_path);
        CHECK(rb_crc.ok && rb_crc.rolled_back_to_prev_slot && !rb_crc.gdn_lz4_compressed &&
              rb_crc.commit_seq == 1 && rb_crc.gdn_payload == gdn_turn1 && rb_crc.token_ids == toks1,
              "torn/corrupted compressed Slot 0 cleanly rolls back to legacy uncompressed Slot 1");

        // Defense-in-depth: forge a valid CRC32C over a CORRUPT LZ4 stream inside Slot 0 -> MUST STILL reject & roll back to Slot 1!
        {
            int fd = ::open(gdn_path.c_str(), O_RDWR);
            CHECK(fd >= 0, "open gdn.slots to inject forged-CRC corrupt LZ4 stream");
            if (fd >= 0) {
                // Corrupt bytes inside the NLV1 stream body while updating payload_crc32c + header_crc32c.
                std::vector<uint8_t> corrupt_pay(static_cast<size_t>(ph2.total_payload_bytes), 0xABu);
                CHECK(::pwrite(fd, corrupt_pay.data(), corrupt_pay.size(), strata::core::kDeltaV2SlotHeaderBytes) ==
                          static_cast<ssize_t>(corrupt_pay.size()),
                      "write corrupt stream payload");
                strata::core::PingPongGdnSlotHeader fh = ph2;
                fh.payload_crc32c = strata::core::nvme_lz4_crc32c(corrupt_pay.data(), corrupt_pay.size());
                fh.header_crc32c = 0u;
                fh.header_crc32c = strata::core::nvme_lz4_crc32c(&fh, strata::core::delta_v2_detail::gdn_header_crc_size(fh));
                CHECK(::pwrite(fd, &fh, sizeof(fh), 0) == static_cast<ssize_t>(sizeof(fh)), "write forged header");
                ::close(fd);
            }
        }
        const auto rb_stream = strata::core::nvme_delta_v2_restore(pfx, kModelFp, kConfigFp, &skey, r2.slot_bytes, nullptr, lock_path);
        CHECK(rb_stream.ok && rb_stream.rolled_back_to_prev_slot && rb_stream.commit_seq == 1 &&
              rb_stream.gdn_payload == gdn_turn1,
              "corrupted LZ4 stream even with valid outer CRC32C cleanly rolls back to Slot 1");

        // Reverse mixed check: Turn 3 (Slot 1) compressed, Turn 4 (Slot 0) uncompressed, corrupt Slot 0 -> rolls back to compressed Slot 1!
        r2.commit_seq = 3;
        r2.gdn_payload = gdn_turn1.data();
        r2.gdn_payload_bytes = gdn_turn1.size();
        r2.token_ids = toks1.data();
        r2.token_count = toks1.size();
        const auto c3 = strata::core::nvme_delta_v2_commit(r2);
        CHECK(c3.ok && c3.gdn_lz4_compressed && c3.slot_written == 1, "Turn 3 compressed into Slot 1 ok");

        unsetenv("STRATA_NVME_LZ4");
        r1.commit_seq = 4;
        const auto c4 = strata::core::nvme_delta_v2_commit(r1);
        CHECK(c4.ok && !c4.gdn_lz4_compressed && c4.slot_written == 0, "Turn 4 uncompressed into Slot 0 ok");
        {
            int fd = ::open(gdn_path.c_str(), O_RDWR);
            if (fd >= 0) {
                const uint8_t junk = 0x77u;
                CHECK(::pwrite(fd, &junk, 1, strata::core::kDeltaV2SlotHeaderBytes + 16) == 1, "corrupt uncompressed Slot 0");
                ::close(fd);
            }
        }
        const auto rb_rev = strata::core::nvme_delta_v2_restore(pfx, kModelFp, kConfigFp, &skey, r1.slot_bytes, nullptr, lock_path);
        CHECK(rb_rev.ok && rb_rev.rolled_back_to_prev_slot && rb_rev.gdn_lz4_compressed &&
              rb_rev.commit_seq == 3 && rb_rev.gdn_payload == gdn_turn1,
              "corrupted uncompressed Slot 0 cleanly rolls back to compressed Slot 1");
    }

    // ---- 6b. Incompressible Random Slot & QSA Auto-Bypass (0% Expansion on Disk!) ----
    {
        setenv("STRATA_NVME_LZ4", "1", 1);
        const std::string pfx = (root / "incompressible_bypass").string();
        const auto rnd_gdn = make_incompressible_random(size_t(1) << 20, 0x1111222233334444ULL);
        const auto rnd_q0 = make_incompressible_random(strata::core::kDeltaV2QsaChunkBytesQ4, 0x5555666677778888ULL);
        const auto rnd_q1 = make_incompressible_random(strata::core::kDeltaV2QsaChunkBytesQ4, 0x9999AAAABBBBCCCCULL);
        const std::vector<const uint8_t*> qchunks = {rnd_q0.data(), rnd_q1.data()};

        strata::core::DeltaV2CommitRequest req{};
        req.base_path_prefix = pfx;
        req.shard_lock_path = lock_path;
        req.commit_seq = 1;
        req.t_leaf = 128;
        req.qsa_chunk_bytes = strata::core::kDeltaV2QsaChunkBytesQ4;
        req.slot_bytes = size_t(4) << 20;
        req.model_fp = kModelFp;
        req.config_fp = kConfigFp;
        req.session_key = skey;
        req.gdn_mode = strata::core::GdnCompressMode::None;
        req.gdn_payload = rnd_gdn.data();
        req.gdn_payload_bytes = rnd_gdn.size();
        req.delta_qsa_chunks = &qchunks;
        const auto cr = strata::core::nvme_delta_v2_commit(req);
        const uint64_t expected_gdn_disk = strata::core::kDeltaV2SlotHeaderBytes + rnd_gdn.size();
        const uint64_t expected_qsa_disk = strata::core::kDeltaV2SlotHeaderBytes + 2 * strata::core::kDeltaV2QsaChunkBytesQ4;
        CHECK(cr.ok && !cr.gdn_lz4_compressed && !cr.qsa_lz4_compressed,
              "incompressible random GDN & QSA auto-bypassed cleanly");
        CHECK(cr.bytes_written_gdn == expected_gdn_disk && cr.bytes_written_qsa == expected_qsa_disk,
              "incompressible random GDN & QSA have EXACT 0% disk expansion");

        strata::core::PingPongGdnSlotHeader ph{};
        std::string perr;
        CHECK(strata::core::nvme_delta_v2_probe(pfx, kModelFp, kConfigFp, &skey, ph, perr, req.slot_bytes, lock_path),
              "probe bypassed slot ok");
        CHECK(ph.slot_flags == 0u, "bypassed incompressible slot clears kFlagLz4Compressed=0");

        const auto rr = strata::core::nvme_delta_v2_restore(pfx, kModelFp, kConfigFp, &skey, req.slot_bytes, nullptr, lock_path);
        CHECK(rr.ok && !rr.gdn_lz4_compressed && !rr.qsa_lz4_compressed &&
              rr.gdn_payload == rnd_gdn && rr.committed_qsa_chunks == 2 &&
              std::memcmp(rr.qsa_chunks_flat.data(), rnd_q0.data(), rnd_q0.size()) == 0 &&
              std::memcmp(rr.qsa_chunks_flat.data() + rnd_q0.size(), rnd_q1.data(), rnd_q1.size()) == 0,
              "bypassed incompressible GDN + QSA restore bit-exact");
    }

    // ---- 6c. LZ4-Framed .qsa.delta Multi-Turn Incremental Append + Mixed Raw Batch + QSA Corruption/Truncation Rollback ----
    {
        setenv("STRATA_NVME_LZ4", "1", 1);
        const std::string pfx = (root / "qsa_lz4_multi_turn").string();
        constexpr size_t kQ = strata::core::kDeltaV2QsaChunkBytesQ4;
        std::vector<std::vector<uint8_t>> chunks;
        for (uint32_t i = 0; i < 6; ++i) chunks.push_back(make_realistic_q4_0_chunk(kQ, 8000u + i));
        // Chunks 6, 7: incompressible random chunks appended into an already LZ4-framed .qsa.delta!
        chunks.push_back(make_incompressible_random(kQ, 0xDEAD0001ULL));
        chunks.push_back(make_incompressible_random(kQ, 0xDEAD0002ULL));

        const auto gdn1 = make_realistic_gdn_fp32(size_t(512) << 10, 301u);
        const auto gdn2 = make_realistic_gdn_fp32(size_t(512) << 10, 302u);
        const auto gdn3 = make_realistic_gdn_fp32(size_t(512) << 10, 303u);

        // Turn 1: chunks [0..3]
        const std::vector<const uint8_t*> b1 = {chunks[0].data(), chunks[1].data(), chunks[2].data(), chunks[3].data()};
        strata::core::DeltaV2CommitRequest req{};
        req.base_path_prefix = pfx;
        req.shard_lock_path = lock_path;
        req.commit_seq = 1;
        req.t_leaf = 256;
        req.already_committed_chunks = 0;
        req.qsa_chunk_bytes = kQ;
        req.slot_bytes = size_t(4) << 20;
        req.model_fp = kModelFp;
        req.config_fp = kConfigFp;
        req.session_key = skey;
        req.use_v3 = true;
        req.qsa_flags = strata::core::kQsaDeltaFlagIncludesPooled;
        req.gdn_mode = strata::core::GdnCompressMode::None;
        req.gdn_payload = gdn1.data();
        req.gdn_payload_bytes = gdn1.size();
        req.delta_qsa_chunks = &b1;
        const auto c1 = strata::core::nvme_delta_v2_commit(req);
        CHECK(c1.ok && c1.qsa_lz4_compressed && c1.bytes_written_qsa < 4 * kQ,
              ("QSA LZ4 Turn 1 ok & compressed: " + c1.error).c_str());

        // Turn 2: append chunks [4..5]
        const std::vector<const uint8_t*> b2 = {chunks[4].data(), chunks[5].data()};
        req.commit_seq = 2;
        req.t_leaf = 384;
        req.already_committed_chunks = 4;
        req.gdn_payload = gdn2.data();
        req.gdn_payload_bytes = gdn2.size();
        req.delta_qsa_chunks = &b2;
        const auto c2 = strata::core::nvme_delta_v2_commit(req);
        CHECK(c2.ok && c2.qsa_lz4_compressed && c2.bytes_written_qsa < 2 * kQ,
              ("QSA LZ4 Turn 2 incremental append ok: " + c2.error).c_str());

        // Record Turn 2 file size for truncation rollback check below.
        struct stat st_t2{};
        const std::string qsa_path = pfx + ".qsa.delta";
        CHECK(::stat(qsa_path.c_str(), &st_t2) == 0, "stat qsa.delta after Turn 2");

        // Turn 3: append incompressible chunks [6..7] (mixed raw batch inside LZ4-framed .qsa.delta!)
        const std::vector<const uint8_t*> b3 = {chunks[6].data(), chunks[7].data()};
        req.commit_seq = 3;
        req.t_leaf = 512;
        req.already_committed_chunks = 6;
        req.gdn_payload = gdn3.data();
        req.gdn_payload_bytes = gdn3.size();
        req.delta_qsa_chunks = &b3;
        const auto c3 = strata::core::nvme_delta_v2_commit(req);
        CHECK(c3.ok, ("QSA LZ4 Turn 3 mixed incompressible append ok: " + c3.error).c_str());

        // Restore Turn 3 via BOTH flat restore and streaming callback!
        const auto rr3 = strata::core::nvme_delta_v2_restore(pfx, kModelFp, kConfigFp, &skey, req.slot_bytes, nullptr, lock_path);
        CHECK(rr3.ok && rr3.qsa_lz4_compressed && rr3.commit_seq == 3 && rr3.committed_qsa_chunks == 8 &&
              rr3.gdn_payload == gdn3 && rr3.qsa_chunks_flat.size() == 8 * kQ,
              ("QSA LZ4 Turn 3 flat restore ok: " + rr3.error).c_str());
        for (size_t i = 0; i < 8; ++i) {
            CHECK(std::memcmp(rr3.qsa_chunks_flat.data() + i * kQ, chunks[i].data(), kQ) == 0,
                  "QSA LZ4 multi-turn restored chunk bit-exact");
        }

        size_t streamed_cnt = 0;
        bool streamed_exact = true;
        const auto rr3_stream = strata::core::nvme_delta_v2_restore(
            pfx, kModelFp, kConfigFp, &skey, req.slot_bytes, nullptr, lock_path, {},
            [&](uint64_t ci, const uint8_t* ptr, size_t n) -> bool {
                if (ci >= 8 || n != kQ || std::memcmp(ptr, chunks[ci].data(), kQ) != 0) streamed_exact = false;
                ++streamed_cnt;
                return true;
            });
        CHECK(rr3_stream.ok && streamed_cnt == 8 && streamed_exact,
              "QSA LZ4 streaming callback restore bit-exact across compressed + bypassed batches");

        // Corrupt Turn 3 QSA batch payload -> MUST roll back cleanly to Turn 2!
        {
            int qfd = ::open(qsa_path.c_str(), O_RDWR);
            CHECK(qfd >= 0, "open qsa.delta to corrupt Turn 3 batch");
            if (qfd >= 0) {
                uint8_t b = 0;
                const off_t off = st_t2.st_size + 128;
                CHECK(::pread(qfd, &b, 1, off) == 1, "read Turn 3 QSA byte");
                b ^= 0xFFu;
                CHECK(::pwrite(qfd, &b, 1, off) == 1, "flip Turn 3 QSA byte");
                ::close(qfd);
            }
        }
        const auto rb_qsa = strata::core::nvme_delta_v2_restore(pfx, kModelFp, kConfigFp, &skey, req.slot_bytes, nullptr, lock_path);
        CHECK(rb_qsa.ok && rb_qsa.rolled_back_to_prev_slot && rb_qsa.commit_seq == 2 &&
              rb_qsa.committed_qsa_chunks == 6 && rb_qsa.gdn_payload == gdn2,
              "corrupted LZ4 QSA Turn 3 batch rolls back cleanly to Turn 2");

        // Truncate .qsa.delta back to Turn 2 boundary -> MUST ALSO roll back cleanly to Turn 2!
        CHECK(::truncate(qsa_path.c_str(), st_t2.st_size) == 0, "truncate LZ4 qsa.delta to Turn 2");
        const auto rb_trunc = strata::core::nvme_delta_v2_restore(pfx, kModelFp, kConfigFp, &skey, req.slot_bytes, nullptr, lock_path);
        CHECK(rb_trunc.ok && rb_trunc.rolled_back_to_prev_slot && rb_trunc.commit_seq == 2 &&
              rb_trunc.committed_qsa_chunks == 6 && rb_trunc.gdn_payload == gdn2,
              "truncated LZ4 qsa.delta rolls back cleanly to Turn 2");
    }

    // ---- 6d. TbwWriteGovernor (93 GB/day Endurance Profile) Charges ACTUAL Compressed Bytes Written ----
    {
        setenv("STRATA_NVME_PERSIST", "1", 1);
        setenv("STRATA_NVME_DELTA_V2", "1", 1);
        setenv("STRATA_NVME_TBW_PROFILE", "endurance_93gb", 1);
        strata::agx::reset_env_for_tests();

        auto& gov = strata::agx::global_tbw_governor();
        gov.reset_for_tests();
        gov.set_force_ram_only_path("/nonexistent/agx_nvme_lz4_force_ram_only");
        CHECK(gov.config().hard_bytes_per_day == 93000000000ULL &&
              gov.config().soft_bytes_per_day == 75000000000ULL,
              "endurance_93gb TBW profile active (75 GB soft / 93 GB hard)");

        const auto gdn_60 = make_realistic_gdn_fp32(size_t(60) << 20, 4242u);
        std::vector<std::vector<uint8_t>> qsa_list;
        std::vector<const uint8_t*> qsa_ptrs;
        for (uint32_t i = 0; i < 8; ++i) {
            qsa_list.push_back(make_realistic_q4_0_chunk(strata::core::kDeltaV2QsaChunkBytesQ4, 9000u + i));
            qsa_ptrs.push_back(qsa_list.back().data());
        }
        std::vector<int32_t> toks(8192);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(i + 1);
        std::string err;

        // Baseline: STRATA_NVME_LZ4=0
        unsetenv("STRATA_NVME_LZ4");
        gov.reset_for_tests();
        gov.set_force_ram_only_path("/nonexistent/agx_nvme_lz4_force_ram_only");
        const std::string pfx_raw = (root / "tbw_raw").string();
        CHECK(strata::agx::conv_nvme_save_session_agx(
                  pfx_raw, "s_raw", "hex_raw", skey.data(), 1, kModelFp, kConfigFp,
                  toks.data(), toks.size(), gdn_60.data(), gdn_60.size(),
                  nullptr, 0, nullptr, 0, qsa_ptrs, 0, strata::core::kDeltaV2QsaChunkBytesQ4,
                  lock_path, err, false, true),
              ("TBW raw save ok: " + err).c_str());
        const uint64_t tbw_raw = gov.rolling_24h_bytes();
        CHECK(gov.reserved_bytes() == 0, "TBW reservation released cleanly after raw commit");

        // Compressed: STRATA_NVME_LZ4=1
        setenv("STRATA_NVME_LZ4", "1", 1);
        gov.reset_for_tests();
        gov.set_force_ram_only_path("/nonexistent/agx_nvme_lz4_force_ram_only");
        const std::string pfx_lz4 = (root / "tbw_lz4").string();
        CHECK(strata::agx::conv_nvme_save_session_agx(
                  pfx_lz4, "s_lz4", "hex_lz4", skey.data(), 1, kModelFp, kConfigFp,
                  toks.data(), toks.size(), gdn_60.data(), gdn_60.size(),
                  nullptr, 0, nullptr, 0, qsa_ptrs, 0, strata::core::kDeltaV2QsaChunkBytesQ4,
                  lock_path, err, false, true),
              ("TBW LZ4 save ok: " + err).c_str());
        const uint64_t tbw_lz4 = gov.rolling_24h_bytes();
        CHECK(gov.reserved_bytes() == 0, "TBW reservation released cleanly after compressed commit");

        const double tbw_reduction = double(tbw_raw) / double(tbw_lz4);
        std::printf("[BENCH] TbwWriteGovernor (93 GB/day cap) 60 MiB GDN + 3.2 MiB Q4_0 QSA:\n");
        std::printf("        Uncompressed TBW charged: %llu B (%.2f MiB)\n",
                    static_cast<unsigned long long>(tbw_raw), double(tbw_raw) / double(1 << 20));
        std::printf("        LZ4+AVX2     TBW charged: %llu B (%.2f MiB) -> %.3fx NVMe write-amp reduction (%.1f%% TBW saved!)\n",
                    static_cast<unsigned long long>(tbw_lz4), double(tbw_lz4) / double(1 << 20),
                    tbw_reduction, 100.0 * (1.0 - double(tbw_lz4) / double(tbw_raw)));
        CHECK(tbw_reduction >= 1.80, "TbwWriteGovernor charges actual compressed bytes (>= 1.8x reduction)");

        // Verify 93 GB/day hard cap still triggers non-stalling RAM-only fallback cleanly!
        gov.commit_reservation(0, 93000000000ULL, false);
        const bool allowed_over_cap = strata::agx::conv_nvme_save_session_agx(
            (root / "tbw_over_cap").string(), "s_cap", "hex_cap", skey.data(), 1, kModelFp, kConfigFp,
            toks.data(), toks.size(), gdn_60.data(), 4096, nullptr, 0, nullptr, 0, {}, 0,
            strata::core::kDeltaV2QsaChunkBytesQ4, lock_path, err, false, false);
        CHECK(!allowed_over_cap && err == "tbw_hard_cap" && gov.reserved_bytes() == 0,
              "93 GB/day TBW hard cap enforces non-stalling RAM-only fallback");

        unsetenv("STRATA_NVME_LZ4");
        unsetenv("STRATA_NVME_PERSIST");
        unsetenv("STRATA_NVME_DELTA_V2");
        unsetenv("STRATA_NVME_TBW_PROFILE");
        strata::agx::reset_env_for_tests();
        gov.reset_for_tests();
    }

    std::filesystem::remove_all(root);
    std::printf("[PASS] Suite 6: NVMe Delta V2/V3 O_DIRECT, mixed Ping-Pong rollback, & 93 GB/day TBW accounting\n");
#endif
}

}  // namespace

int main() {
    test_crc32c_hw_vs_sw_parity();
    test_avx2_byte_shuffle_parity();
    test_lz4_rfc_interop_and_hostile_bounds();
    test_60mib_gdn_ratio_and_throughput();
    test_q4_0_and_incompressible_bypass();
    test_nvme_delta_v2_e2e_and_tbw();

    if (g_failures == 0) {
        std::printf("\n[ALL PASS] agx_nvme_lz4_test: 6/6 suites passed (failures=0)\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] agx_nvme_lz4_test: %d failure(s)\n", g_failures);
    return 1;
}
