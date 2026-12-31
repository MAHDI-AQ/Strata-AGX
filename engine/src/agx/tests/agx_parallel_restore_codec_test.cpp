// engine/src/agx/tests/agx_parallel_restore_codec_test.cpp
// Pure-CPU unit tests for:
//   1. AVX2 NLV1 L2 GDN codec (0-ULP SHA-256 bit-exact, zero-expansion bypass, fail-closed corruption)
//   2. Mixed GDN1 + GDNA + NLV1 validator & decompressor dispatch across gdn_compress.hpp & nvme_delta_v2.hpp
//   3. Single-stage & 4-stage multi-GPU STRSESS02 Delta V2 round-trip with raw + GDN1 + GDNA + NLV1 GDN
//   4. Background spill_write thread cap (2..4T while foreground busy) + full-16T foreground L3 restore
//   5. Nested NvmeLz4WorkerPool deadlock-free execution (GDNA multi-stripe wrapping NLV1 blocks)

#define STRATA_Q4_OPT 1
#define STRATA_AGX_EXT 1

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gdn_compress.hpp"
#include "strata/agx/merkle_cursor.hpp"
#include "strata/agx/nvme_delta_v2.hpp"
#include "strata/agx/nvme_lz4_stream.hpp"
#include "strata/agx/sparse_gdn_anchors.hpp"
#include "strata/core/conversation_cache.hpp"

// Standalone pure-CPU test stubs for the AGX bridge globals referenced by nvme_delta_v2.hpp.
namespace strata::agx {
const EnvFlags& env() noexcept {
    static EnvFlags cfg{};
    return cfg;
}
bool conv_nvme_delta_v2_enabled_agx() noexcept {
    return strata::core::nvme_delta_v2_enabled();
}
bool conv_delta_v2_precheck_tbw_agx(bool, uint64_t, uint16_t, uint64_t, uint64_t& backoff_ms,
                                    const char** why) noexcept {
    backoff_ms = 0;
    if (why) *why = nullptr;
    return true;
}
void conv_delta_v2_commit_tbw_agx(uint64_t, uint64_t, bool) noexcept {}
void conv_delta_v2_release_tbw_agx(uint64_t) noexcept {}
strata::core::SharedKvTier0Index& conv_tier0_index_agx() {
    static strata::core::SharedKvTier0Index idx{};
    return idx;
}
strata::core::MerklePrefixRing& conv_merkle_ring_agx() {
    static strata::core::MerklePrefixRing ring{};
    return ring;
}
}  // namespace strata::agx

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                \
            ++g_failures;                                                                          \
            return;                                                                                \
        }                                                                                          \
    } while (0)

std::vector<uint8_t> make_realistic_fp32_gdn(size_t n_bytes, uint32_t seed) {
    std::vector<uint8_t> out(n_bytes, 0u);
    const size_t n_f = n_bytes / sizeof(float);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    constexpr size_t kRowLen = 128u;
    for (size_t i = 0; i < n_f; ++i) {
        const size_t row = i / kRowLen;
        float v = 0.0f;
        if ((i % 2053u) == 1u) {
            uint32_t bits = 0x80000000u;  // -0.0f
            std::memcpy(&v, &bits, 4);
        } else if ((i % 4099u) == 2u) {
            uint32_t bits = 0x7FC00042u;  // quiet NaN payload
            std::memcpy(&v, &bits, 4);
        } else if ((i % 4099u) == 3u) {
            uint32_t bits = 0x00000123u;  // subnormal
            std::memcpy(&v, &bits, 4);
        } else if ((row % 3u) == 0u) {
            v = 0.0f;  // inactive GDN recurrent row
        } else {
            // Clustered exponents matching active GDN recurrent states.
            v = dist(rng) * ((i & 15u) < 12u ? 0.125f : 2.0f);
        }
        std::memcpy(out.data() + i * 4u, &v, 4u);
    }
    return out;
}

std::array<uint8_t, 32> sha256_vec(const std::vector<uint8_t>& v) {
    return strata::core::delta_v2_detail::sha256_bytes(v.data(), v.size());
}

strata::core::SavedConversation make_conv_stage(uint32_t seed, size_t gdn_bytes, size_t kv_bytes, size_t n_tokens) {
    strata::core::SavedConversation c{};
    c.geometry.fill(1);
    c.geometry[0] = 2048;
    c.layer_lo = 0;
    c.layer_hi = 10;
    c.live.ids.resize(n_tokens);
    for (size_t i = 0; i < n_tokens; ++i) c.live.ids[i] = static_cast<int32_t>(100 + ((i + seed) % 50000));
    c.live.gdn = make_realistic_fp32_gdn(gdn_bytes, seed);
    c.live.ple.assign(256u, static_cast<uint8_t>(seed & 0xFFu));
    c.live.tails.assign(512u, static_cast<uint8_t>((seed + 1u) & 0xFFu));
    c.live.dead.assign(128u, static_cast<uint8_t>((seed + 2u) & 0xFFu));
    c.live.block_pos.assign(16u, static_cast<uint8_t>((seed + 3u) & 0xFFu));

    strata::core::ConversationKv kv{};
    kv.format = 2;
    kv.cells = 256;
    kv.heads = 4;
    kv.head_dim = 128;
    kv.page_size = 64;
    kv.pooled_rows = 65;
    kv.idx_dim = 64;
    auto fill_buf = [&](strata::core::ConversationBuffer& b, size_t sz, uint8_t tag) {
        b.resize(sz);
        std::vector<uint8_t> tmp(sz);
        for (size_t i = 0; i < sz; ++i) tmp[i] = static_cast<uint8_t>((i * 31u + seed + tag) & 0xFFu);
        size_t pos = 0;
        b.visit(0, sz, [&](uint8_t* p, size_t n, size_t) {
            std::memcpy(p, tmp.data() + pos, n);
            pos += n;
            return true;
        });
    };
    fill_buf(kv.k, kv_bytes, 1u);
    fill_buf(kv.v, kv_bytes, 2u);
    fill_buf(kv.pooled, 16384u, 5u);
    c.kv.push_back(std::move(kv));
    return c;
}

void test_nlv1_gdn1_gdna_codec_0ulp() {
    constexpr size_t kGdnBytes = size_t(4) << 20;  // 4 MiB = 16 x 256 KiB blocks
    const auto raw = make_realistic_fp32_gdn(kGdnBytes, 101u);
    const auto raw_sha = sha256_vec(raw);

    // 1. Default L2 codec emits NLV1
    std::vector<uint8_t> nlv1_blob;
    std::string err;
    CHECK(strata::core::gdn_l2_compress_raw_bytes(raw.data(), raw.size(), nlv1_blob, err),
          "gdn_l2_compress_raw_bytes succeeds on realistic FP32 GDN");
    CHECK(nlv1_blob.size() >= 32u && nlv1_blob.size() < (kGdnBytes * 75u) / 100u,
          "NLV1 shrinks realistic FP32 GDN by >25%");
    const uint32_t magic = strata::core::gdn_detail::load_u32_le(nlv1_blob.data());
    CHECK(magic == strata::core::kNvmeLz4StreamMagic, "default L2 GDN codec emits NLV1 magic");
    CHECK(strata::core::gdn_l2_validate_blob(nlv1_blob.data(), nlv1_blob.size(), kGdnBytes),
          "gdn_l2_validate_blob accepts NLV1");
    CHECK(!strata::core::gdn_l2_validate_blob(nlv1_blob.data(), nlv1_blob.size(), kGdnBytes + 4u),
          "gdn_l2_validate_blob rejects mismatched expected_raw_bytes");

    std::vector<uint8_t> dec_nlv1;
    CHECK(strata::core::gdn_l2_decompress_raw_bytes(nlv1_blob.data(), nlv1_blob.size(), kGdnBytes, dec_nlv1, err),
          "gdn_l2_decompress_raw_bytes decodes NLV1");
    CHECK(dec_nlv1 == raw && sha256_vec(dec_nlv1) == raw_sha, "NLV1 round-trip is 0-ULP SHA-256 bit-exact");

    // 2. Legacy GDN1 reader compat
    std::vector<uint8_t> gdn1_blob;
    CHECK(strata::core::gdn_l2_compress_raw_bytes_gdn1(raw.data(), raw.size(), gdn1_blob, err),
          "legacy GDN1 compression succeeds");
    CHECK(strata::core::gdn_detail::load_u32_le(gdn1_blob.data()) == strata::core::GdnCompressedBlob::kMagic,
          "legacy blob carries GDN1 magic");
    CHECK(strata::core::gdn_l2_validate_blob(gdn1_blob.data(), gdn1_blob.size(), kGdnBytes),
          "gdn_l2_validate_blob accepts GDN1");
    std::vector<uint8_t> dec_gdn1;
    CHECK(strata::core::gdn_l2_decompress_raw_bytes(gdn1_blob.data(), gdn1_blob.size(), kGdnBytes, dec_gdn1, err),
          "gdn_l2_decompress_raw_bytes decodes GDN1");
    CHECK(dec_gdn1 == raw && sha256_vec(dec_gdn1) == raw_sha, "GDN1 round-trip is 0-ULP SHA-256 bit-exact");

    // 3. Multi-stripe GDNA reader compat (also tests nested NvmeLz4WorkerPool deadlock safety)
    std::vector<uint8_t> gdna_blob;
    CHECK(strata::agx::sparse_anchor_compress_gdn_lossless(raw.data(), raw.size(), 8u, gdna_blob, err),
          "GDNA multi-stripe lossless compression succeeds without nested pool deadlock");
    CHECK(strata::core::gdn_detail::load_u32_le(gdna_blob.data()) == strata::core::kGdnAnchorBlobMagic,
          "GDNA blob carries GDNA magic");
    CHECK(strata::core::gdn_l2_validate_blob(gdna_blob.data(), gdna_blob.size(), kGdnBytes),
          "gdn_l2_validate_blob accepts GDNA");
    std::vector<uint8_t> dec_gdna;
    CHECK(strata::core::gdn_l2_decompress_raw_bytes(gdna_blob.data(), gdna_blob.size(), kGdnBytes, dec_gdna, err),
          "gdn_l2_decompress_raw_bytes decodes GDNA");
    CHECK(dec_gdna == raw && sha256_vec(dec_gdna) == raw_sha, "GDNA round-trip is 0-ULP SHA-256 bit-exact");

    // 4. Corruption fails closed across all 3 formats
    auto bad_nlv1 = nlv1_blob;
    bad_nlv1[28] ^= 0xFFu;  // corrupt header_crc32c
    CHECK(!strata::core::gdn_l2_validate_blob(bad_nlv1.data(), bad_nlv1.size(), kGdnBytes),
          "corrupted NLV1 header CRC rejected");
    auto trunc_gdna = gdna_blob;
    trunc_gdna.resize(trunc_gdna.size() / 2u);
    CHECK(!strata::core::gdn_l2_validate_blob(trunc_gdna.data(), trunc_gdna.size(), kGdnBytes),
          "truncated GDNA blob rejected");

    // 5. Incompressible random bytes auto-bypass with 0% expansion
    std::vector<uint8_t> rnd(65536u);
    std::mt19937 rng(999u);
    for (auto& b : rnd) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<uint8_t> rnd_out;
    CHECK(!strata::core::gdn_l2_compress_raw_bytes(rnd.data(), rnd.size(), rnd_out, err),
          "incompressible random buffer cleanly bypasses");
    CHECK(rnd_out.empty(), "bypassed output buffer is empty");

    std::printf("[PASS] Suite 1: NLV1/GDN1/GDNA 0-ULP codec & fail-closed validation "
                "(4.00 MiB -> NLV1 %.2f MiB, GDN1 %.2f MiB, GDNA %.2f MiB)\n",
                double(nlv1_blob.size()) / double(1 << 20),
                double(gdn1_blob.size()) / double(1 << 20),
                double(gdna_blob.size()) / double(1 << 20));
}

void test_multistage_l2_cache_roundtrip() {
    constexpr size_t kGdnBytes = size_t(2) << 20;
    auto img = make_conv_stage(10u, kGdnBytes, 16384u, 4096u);
    for (uint32_t s = 1u; s <= 3u; ++s) {
        img.stage_images.push_back(make_conv_stage(10u + s, kGdnBytes, 16384u, 4096u));
    }
    std::array<std::array<uint8_t, 32>, 4> orig_sha{};
    orig_sha[0] = sha256_vec(img.live.gdn);
    for (size_t s = 0; s < 3u; ++s) orig_sha[s + 1u] = sha256_vec(img.stage_images[s].live.gdn);

    strata::core::ConversationCache cache(size_t(128) << 20, 4u);
    cache.set_l2_gdn_compress(true);
    cache.set_l2_gdn_compress_async(true);
    CHECK(cache.put(std::move(img)), "4-stage L2 async put succeeds");
    const uint64_t ser = cache.serial_at(0);
    cache.wait_async_for(ser);

    const auto* parked = cache.find(ser);
    CHECK(parked != nullptr && parked->live.gdn_l2_compressed, "stage 0 live.gdn compressed in L2");
    CHECK(strata::core::gdn_detail::load_u32_le(parked->live.gdn.data()) == strata::core::kNvmeLz4StreamMagic,
          "stage 0 L2 async pool emitted NLV1");
    for (size_t s = 0; s < 3u; ++s) {
        CHECK(parked->stage_images[s].live.gdn_l2_compressed, "peer stage live.gdn compressed in L2");
        CHECK(strata::core::gdn_detail::load_u32_le(parked->stage_images[s].live.gdn.data()) ==
                  strata::core::kNvmeLz4StreamMagic,
              "peer stage L2 async pool emitted NLV1");
    }

    std::string verr;
    CHECK(strata::core::validate_l2_gdn_for_spill_local(*parked, verr),
          "validate_l2_gdn_for_spill_local passes on 4-stage NLV1 snapshot");

    auto restored = cache.take(0);
    CHECK(!restored.live.gdn_l2_compressed && sha256_vec(restored.live.gdn) == orig_sha[0],
          "stage 0 take() restored bit-exact SHA-256");
    for (size_t s = 0; s < 3u; ++s) {
        CHECK(!restored.stage_images[s].live.gdn_l2_compressed &&
                  sha256_vec(restored.stage_images[s].live.gdn) == orig_sha[s + 1u],
              "peer stage take() restored bit-exact SHA-256");
    }
    std::printf("[PASS] Suite 2: 4-stage L2 ConversationCache async NLV1 round-trip (0-ULP SHA-256)\n");
}

void test_bg_spill_thread_cap_and_fg_16t() {
    constexpr size_t kBufBytes = size_t(8) << 20;  // 32 blocks @ 256 KiB
    const auto raw = make_realistic_fp32_gdn(kBufBytes, 777u);
    std::vector<uint8_t> comp_bg;
    std::vector<uint8_t> comp_fg;

    // 1. Background spill while foreground busy -> MUST cap to 2..4 threads.
    {
        strata::core::NvmeLz4ForegroundBusyGuard fg_guard(true);
        strata::core::NvmeLz4BackgroundThrottleScope bg_scope{};
        const auto cres = strata::core::nvme_lz4_compress(
            raw.data(), raw.size(), comp_bg, strata::core::NvmeLz4Filter::Fp32ByteShuffle,
            strata::core::kNvmeLz4DefaultBlockBytes, /*max_threads=*/0u, 100u, false);
        CHECK(cres.ok && !cres.bypassed, "bg throttled NLV1 compress succeeds");
        CHECK(cres.threads_used >= 1u && cres.threads_used <= 4u,
              "background spill_write throttled to <= 4 threads while foreground busy");
        std::printf("  [info] bg spill while fg busy used %u threads (expected 2..4)\n", cres.threads_used);
    }

    // 2. Foreground compress & foreground L3 restore (even while fg busy) -> MUST stay full multi-thread.
    {
        strata::core::NvmeLz4ForegroundBusyGuard fg_guard(true);
        const auto cres = strata::core::nvme_lz4_compress(
            raw.data(), raw.size(), comp_fg, strata::core::NvmeLz4Filter::Fp32ByteShuffle,
            strata::core::kNvmeLz4DefaultBlockBytes, /*max_threads=*/0u, 100u, false);
        CHECK(cres.ok && !cres.bypassed, "foreground NLV1 compress succeeds");
        const uint32_t expected_fg = strata::core::nvme_lz4_detail::NvmeLz4WorkerPool::default_thread_count();
        CHECK(cres.threads_used == expected_fg, "foreground path uses full worker pool (up to 16T)");

        std::vector<uint8_t> dec(kBufBytes);
        std::string derr;
        CHECK(strata::core::nvme_lz4_decompress(comp_bg.data(), comp_bg.size(), dec.data(), dec.size(), 0u, &derr),
              "foreground L3 restore decompresses bg-written NLV1 bit-exact");
        CHECK(dec == raw, "bg-written NLV1 decodes 0-ULP bit-exact");
        std::printf("  [info] foreground pool threads=%u (hw_default=%u)\n", cres.threads_used, expected_fg);
    }

    std::printf("[PASS] Suite 3: Background spill cap (2..4T) + full-16T foreground L3 restore verified\n");
}

#if !defined(_WIN32)
void test_nvme_delta_v2_mixed_gdn1_gdna_nlv1_roundtrip() {
    ::setenv("STRATA_NVME_DELTA_V2", "1", 1);
    ::setenv("STRATA_NVME_LZ4", "1", 1);

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("strata_par_restore_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    struct DummyId {
        uint64_t model = 0x1122334455667788ULL;
        uint64_t config = 0x99AABBCCDDEEFF00ULL;
    } id;

    struct DummyLimits {
        std::optional<std::array<int64_t, 18>> geometry;
        std::optional<std::pair<int64_t, int64_t>> layer_range;
        uint64_t max_tokens = 100000;
        uint64_t max_checkpoints = 64;
        uint64_t max_kv_layers = 16;
        std::array<uint64_t, 5> max_state_bytes{64ULL << 20, 64ULL << 20, 64ULL << 20, 64ULL << 20, 64ULL << 20};
        std::vector<std::array<uint64_t, 5>> max_kv_bytes;
        std::function<bool(uint64_t, std::string&)> admit;
    } lim;

    constexpr size_t kGdnBytes = size_t(1) << 20;
    constexpr size_t kKvBytes = size_t(512) << 10;

    // Test single-stage across ALL 4 live.gdn encodings: raw, GDN1, GDNA, NLV1.
    for (int mode = 0; mode < 4; ++mode) {
        auto img = make_conv_stage(static_cast<uint32_t>(50 + mode), kGdnBytes, kKvBytes, 4096u);
        const auto orig_gdn = img.live.gdn;
        const auto orig_sha = sha256_vec(orig_gdn);
        std::string err;

        if (mode == 1) {
            std::vector<uint8_t> comp;
            CHECK(strata::core::gdn_l2_compress_raw_bytes_gdn1(orig_gdn.data(), orig_gdn.size(), comp, err),
                  "prep GDN1 single-stage");
            img.live.gdn = std::move(comp);
            img.live.gdn_l2_compressed = true;
            img.live.gdn_uncompressed_bytes = kGdnBytes;
        } else if (mode == 2) {
            std::vector<uint8_t> comp;
            CHECK(strata::agx::sparse_anchor_compress_gdn_lossless(orig_gdn.data(), orig_gdn.size(), 4u, comp, err),
                  "prep GDNA single-stage");
            img.live.gdn = std::move(comp);
            img.live.gdn_l2_compressed = true;
            img.live.gdn_uncompressed_bytes = kGdnBytes;
        } else if (mode == 3) {
            std::vector<uint8_t> comp;
            CHECK(strata::core::gdn_l2_compress_raw_bytes(orig_gdn.data(), orig_gdn.size(), comp, err),
                  "prep NLV1 single-stage");
            img.live.gdn = std::move(comp);
            img.live.gdn_l2_compressed = true;
            img.live.gdn_uncompressed_bytes = kGdnBytes;
        }

        const uint64_t serial = static_cast<uint64_t>(100 + mode);
        const auto sess_path = tmp_dir / ("conv-" + std::to_string(serial) + ".session");
        size_t written = 0;
        {
            strata::core::NvmeLz4ForegroundBusyGuard fg(true);
            strata::core::NvmeLz4BackgroundThrottleScope bg{};
            CHECK(strata::agx::conv_nvme_spill_write_v2_agx(
                      tmp_dir, serial, sess_path, img, id, written, err, /*durable=*/false),
                  "conv_nvme_spill_write_v2_agx succeeds for raw/GDN1/GDNA/NLV1");
        }

        strata::core::SavedConversation restored{};
        size_t bytes_read = 0;
        bool is_v2 = false;
        CHECK(strata::agx::conv_nvme_spill_read_v2_agx(
                  tmp_dir, sess_path, id, lim, restored, bytes_read, is_v2, err),
              "conv_nvme_spill_read_v2_agx restores raw/GDN1/GDNA/NLV1");
        CHECK(is_v2, "restored stub recognized as STRSESS02");
        CHECK(!restored.live.gdn_l2_compressed, "restored live.gdn is uncompressed FP32");
        CHECK(restored.live.gdn == orig_gdn && sha256_vec(restored.live.gdn) == orig_sha,
              "single-stage Delta V2 round-trip bit-exact SHA-256");
    }

    // Test 4-stage multi-GPU snapshot mixing raw + GDN1 + GDNA + NLV1 across stages 0..3.
    {
        auto img = make_conv_stage(200u, kGdnBytes, kKvBytes, 4096u);
        std::array<std::vector<uint8_t>, 4> orig_gdn{};
        orig_gdn[0] = img.live.gdn;
        for (size_t s = 0; s < 3u; ++s) {
            img.stage_images.push_back(make_conv_stage(static_cast<uint32_t>(201u + s), kGdnBytes, kKvBytes, 4096u));
            orig_gdn[s + 1u] = img.stage_images[s].live.gdn;
        }
        std::string err;
        // Stage 0 = NLV1, Stage 1 = GDN1, Stage 2 = GDNA, Stage 3 = raw
        {
            std::vector<uint8_t> c0;
            CHECK(strata::core::gdn_l2_compress_raw_bytes(orig_gdn[0].data(), kGdnBytes, c0, err), "stage0 NLV1");
            img.live.gdn = std::move(c0);
            img.live.gdn_l2_compressed = true;
            img.live.gdn_uncompressed_bytes = kGdnBytes;
        }
        {
            std::vector<uint8_t> c1;
            CHECK(strata::core::gdn_l2_compress_raw_bytes_gdn1(orig_gdn[1].data(), kGdnBytes, c1, err), "stage1 GDN1");
            img.stage_images[0].live.gdn = std::move(c1);
            img.stage_images[0].live.gdn_l2_compressed = true;
            img.stage_images[0].live.gdn_uncompressed_bytes = kGdnBytes;
        }
        {
            std::vector<uint8_t> c2;
            CHECK(strata::agx::sparse_anchor_compress_gdn_lossless(orig_gdn[2].data(), kGdnBytes, 4u, c2, err),
                  "stage2 GDNA");
            img.stage_images[1].live.gdn = std::move(c2);
            img.stage_images[1].live.gdn_l2_compressed = true;
            img.stage_images[1].live.gdn_uncompressed_bytes = kGdnBytes;
        }

        const uint64_t serial = 200u;
        const auto sess_path = tmp_dir / "conv-200.session";
        size_t written = 0;
        CHECK(strata::agx::conv_nvme_spill_write_v2_agx(
                  tmp_dir, serial, sess_path, img, id, written, err, /*durable=*/false),
              "4-stage mixed NLV1+GDN1+GDNA+raw Delta V2 write succeeds");

        std::vector<DummyLimits> slim(3u, lim);
        strata::core::SavedConversation restored{};
        size_t bytes_read = 0;
        bool is_v2 = false;
        CHECK(strata::agx::conv_nvme_spill_read_v2_agx(
                  tmp_dir, sess_path, id, lim, restored, bytes_read, is_v2, err, &slim),
              "4-stage mixed NLV1+GDN1+GDNA+raw Delta V2 restore succeeds");
        CHECK(is_v2 && restored.stage_images.size() == 3u, "4-stage count preserved");
        CHECK(restored.live.gdn == orig_gdn[0], "stage 0 (NLV1) bit-exact");
        CHECK(restored.stage_images[0].live.gdn == orig_gdn[1], "stage 1 (GDN1) bit-exact");
        CHECK(restored.stage_images[1].live.gdn == orig_gdn[2], "stage 2 (GDNA) bit-exact");
        CHECK(restored.stage_images[2].live.gdn == orig_gdn[3], "stage 3 (raw) bit-exact");
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("[PASS] Suite 4: Delta V2 STRSESS02 mixed raw+GDN1+GDNA+NLV1 (single-stage + 4-stage) 0-ULP SHA-256\n");
}
#endif

void test_parallel_restore_device_dst_routes_to_h2d() {
    using strata::core::ParallelRestorePtrKindAgx;
    using strata::core::parallel_restore_dispatch_kv_parts_agx;
    using strata::core::parallel_restore_dst_is_cpu_writable_agx;

    // 1. Verify per-pointer-kind CPU-writability predicate (cures WDDM/WSL2 kv_mode==1 0x274000000 SIGSEGV).
    CHECK(parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::UnregisteredHost, true, false),
          "UnregisteredHost without distinct device alias is CPU-writable");
    CHECK(parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::PinnedHost, true, false),
          "PinnedHost with matching hostPointer is CPU-writable");
    CHECK(!parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::PinnedHost, false, false),
          "PinnedHost with non-matching hostPointer (device alias) MUST NOT use host memcpy");
    CHECK(!parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::PinnedHost, true, true),
          "State with distinct host_cpu_base != host_device_base MUST NOT use host memcpy");
    CHECK(!parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::UnregisteredHost, true, true),
          "Distinct host_cpu_base != host_device_base overrides UnregisteredHost to H2D");
    CHECK(!parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::Device, false, false),
          "Device pointer MUST route to H2D (never host memcpy)");
    CHECK(!parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::Managed, false, false),
          "Managed pointer MUST route to H2D");
    CHECK(!parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::QueryError, false, false),
          "cudaPointerGetAttributes error MUST fail closed to H2D");

    // Helper to build a 5-part ConversationKv payload with known byte patterns.
    std::array<strata::core::ConversationBuffer, 5> src_bufs{};
    std::array<std::vector<uint8_t>, 5> expected{};
    const std::array<size_t, 5> full_sizes = {16384u, 16384u, 4096u, 4096u, 2048u};
    for (size_t i = 0; i < 5; ++i) {
        expected[i].resize(full_sizes[i]);
        for (size_t b = 0; b < full_sizes[i]; ++b) {
            expected[i][b] = static_cast<uint8_t>((b * 37u + i * 19u + 7u) & 0xFFu);
        }
        src_bufs[i].resize(full_sizes[i]);
        size_t pos = 0;
        src_bufs[i].visit(0, full_sizes[i], [&](uint8_t* p, size_t n, size_t) {
            std::memcpy(p, expected[i].data() + pos, n);
            pos += n;
            return true;
        });
    }

    // 2. Regression: unmapped device VA (0x274000000 + part*0x400000, typical WDDM/WSL2 kv_mode==1 alias)
    //    MUST route 100% to H2D and perform ZERO host memcpy calls (a host memcpy here would SIGSEGV).
    {
        constexpr uintptr_t kFakeDevBase = uintptr_t{0x274000000ULL};
        constexpr uintptr_t kStride = uintptr_t{0x400000ULL};
        const std::array<void*, 5> dev_dst = {
            reinterpret_cast<void*>(kFakeDevBase + 0u * kStride),
            reinterpret_cast<void*>(kFakeDevBase + 1u * kStride),
            reinterpret_cast<void*>(kFakeDevBase + 2u * kStride),
            reinterpret_cast<void*>(kFakeDevBase + 3u * kStride),
            reinterpret_cast<void*>(kFakeDevBase + 4u * kStride),
        };
        size_t host_calls = 0;
        size_t h2d_calls = 0;
        std::array<std::vector<uint8_t>, 5> h2d_captured{};
        for (size_t i = 0; i < 5; ++i) h2d_captured[i].resize(full_sizes[i], 0u);
        std::string err;

        const bool ok = parallel_restore_dispatch_kv_parts_agx(
            dev_dst, full_sizes,
            [&](size_t part, size_t nbytes, auto&& fn) { return src_bufs[part].visit(0, nbytes, fn); },
            [&](const void*) {
                return parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::Device, false, false);
            },
            [&](void* out, const void* in, size_t n) {
                ++host_calls;
                std::memcpy(out, in, n);  // Deliberately dereferences `out`: would SIGSEGV if ever called on dev_dst.
            },
            [&](void* out, const void* in, size_t n, std::string&) {
                ++h2d_calls;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(out);
                const size_t part = static_cast<size_t>((addr - kFakeDevBase) / kStride);
                const size_t off = static_cast<size_t>((addr - kFakeDevBase) % kStride);
                if (part >= 5u || off + n > h2d_captured[part].size()) return false;
                std::memcpy(h2d_captured[part].data() + off, in, n);
                return true;
            },
            err);
        CHECK(ok, "device-VA parallel_restore_dispatch_kv_parts_agx succeeds without touching CPU VA");
        CHECK(host_calls == 0u, "device-VA dst must make ZERO host memcpy calls");
        CHECK(h2d_calls >= 5u, "device-VA dst must route all 5 parts through H2D");
        for (size_t i = 0; i < 5; ++i) {
            CHECK(h2d_captured[i] == expected[i], "H2D captured bytes match source bit-exact");
        }
    }

    // 3. Mixed per-buffer routing + prefix truncation (simulates conversation_kv_restore_prefix):
    //    parts 0 (PinnedHost) & 2 (UnregisteredHost) -> host memcpy;
    //    parts 1 (Device 0x274400000), 3 (QueryError), 4 (idx_pooled) -> H2D.
    {
        std::vector<uint8_t> host_part0(8192u, 0u);
        std::vector<uint8_t> host_part2(2048u, 0u);
        constexpr uintptr_t kDev1 = uintptr_t{0x274400000ULL};
        constexpr uintptr_t kDev3 = uintptr_t{0x274C00000ULL};
        constexpr uintptr_t kDev4 = uintptr_t{0x275000000ULL};
        const std::array<void*, 5> mixed_dst = {
            host_part0.data(),
            reinterpret_cast<void*>(kDev1),
            host_part2.data(),
            reinterpret_cast<void*>(kDev3),
            reinterpret_cast<void*>(kDev4),
        };
        const std::array<size_t, 5> prefix_sizes = {8192u, 8192u, 2048u, 2048u, 1024u};
        std::vector<uint8_t> h2d_part1(8192u, 0u);
        std::vector<uint8_t> h2d_part3(2048u, 0u);
        std::vector<uint8_t> h2d_part4(1024u, 0u);
        size_t host_bytes = 0;
        size_t h2d_bytes = 0;
        std::string err;

        const bool ok = parallel_restore_dispatch_kv_parts_agx(
            mixed_dst, prefix_sizes,
            [&](size_t part, size_t nbytes, auto&& fn) { return src_bufs[part].visit(0, nbytes, fn); },
            [&](const void* ptr) {
                if (ptr == host_part0.data())
                    return parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::PinnedHost, true, false);
                if (ptr == host_part2.data())
                    return parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::UnregisteredHost, true, false);
                if (ptr == reinterpret_cast<const void*>(kDev1))
                    return parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::Device, false, false);
                return parallel_restore_dst_is_cpu_writable_agx(ParallelRestorePtrKindAgx::QueryError, false, false);
            },
            [&](void* out, const void* in, size_t n) {
                host_bytes += n;
                std::memcpy(out, in, n);
            },
            [&](void* out, const void* in, size_t n, std::string&) {
                h2d_bytes += n;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(out);
                if (addr >= kDev1 && addr + n <= kDev1 + h2d_part1.size()) {
                    std::memcpy(h2d_part1.data() + (addr - kDev1), in, n);
                    return true;
                }
                if (addr >= kDev3 && addr + n <= kDev3 + h2d_part3.size()) {
                    std::memcpy(h2d_part3.data() + (addr - kDev3), in, n);
                    return true;
                }
                if (addr >= kDev4 && addr + n <= kDev4 + h2d_part4.size()) {
                    std::memcpy(h2d_part4.data() + (addr - kDev4), in, n);
                    return true;
                }
                return false;
            },
            err);
        CHECK(ok, "mixed host+device prefix restore dispatch succeeds");
        CHECK(host_bytes == 8192u + 2048u, "host memcpy copied exact bytes for CPU-writable parts 0 & 2");
        CHECK(h2d_bytes == 8192u + 2048u + 1024u, "H2D copied exact bytes for non-host parts 1, 3 & pooled part 4");
        CHECK(std::equal(host_part0.begin(), host_part0.end(), expected[0].begin()), "host part 0 prefix bit-exact");
        CHECK(std::equal(h2d_part1.begin(), h2d_part1.end(), expected[1].begin()), "device part 1 prefix bit-exact");
        CHECK(std::equal(host_part2.begin(), host_part2.end(), expected[2].begin()), "host part 2 prefix bit-exact");
        CHECK(std::equal(h2d_part3.begin(), h2d_part3.end(), expected[3].begin()), "query-error part 3 prefix bit-exact");
        CHECK(std::equal(h2d_part4.begin(), h2d_part4.end(), expected[4].begin()), "pooled part 4 prefix bit-exact");
    }

    // 4. Null destination for non-empty part fails closed.
    {
        std::array<void*, 5> bad_dst = {nullptr, nullptr, nullptr, nullptr, nullptr};
        std::array<size_t, 5> sizes = {64u, 0u, 0u, 0u, 0u};
        std::string err;
        const bool ok = parallel_restore_dispatch_kv_parts_agx(
            bad_dst, sizes,
            [&](size_t part, size_t nbytes, auto&& fn) { return src_bufs[part].visit(0, nbytes, fn); },
            [](const void*) { return false; },
            [](void*, const void*, size_t) {},
            [](void*, const void*, size_t, std::string&) { return true; },
            err);
        CHECK(!ok && !err.empty(), "null non-empty dst fails closed with error message");
    }

    std::printf("[PASS] Suite 5: Parallel restore device/non-host dst -> H2D routing regression (0 host memcpy on device VA)\n");
}

}  // namespace

int main() {
    test_nlv1_gdn1_gdna_codec_0ulp();
    test_multistage_l2_cache_roundtrip();
    test_bg_spill_thread_cap_and_fg_16t();
#if !defined(_WIN32)
    test_nvme_delta_v2_mixed_gdn1_gdna_nlv1_roundtrip();
#endif
    test_parallel_restore_device_dst_routes_to_h2d();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PARALLEL RESTORE & NLV1/GDN1/GDNA CODEC TESTS PASSED (0 failures)\n");
    return 0;
}
