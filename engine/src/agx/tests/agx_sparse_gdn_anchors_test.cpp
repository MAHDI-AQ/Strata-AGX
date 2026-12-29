// src/agx/tests/agx_sparse_gdn_anchors_test.cpp
// Standalone CPU verification for Zero-ULP SuffixReplay Global Sparse GDN Anchor Table:
//   Suite 1: SHA-256 keying determinism & sensitivity (tokens, images, geom, cvec, loop_key, lora_key, stage_layout)
//   Suite 2: Chunk-boundary snapping (K_anchor=4096, multiple of idx_block=4 & chunk=2048; NEVER mid-chunk!)
//   Suite 3: 16T lossless Fp32ExpSplitLz4 (mode=2 ONLY) bit-exact (memcmp==0) round-trip of ALL 5 states
//            (z.gdn, z.ple + ple_prev[2], z.tails, z.dead, z.block_pos) + ban on lossy BF16/FP8 headers
//   Suite 4: Host RAM cap (STRATA_GDN_ANCHOR_MAX_MIB) LRU eviction + HOST_RAM_FLOOR_MIB auto-eviction & refusal
//   Suite 5: Atomic stages_done == P (PP2/PP4) publication latch, duplicate idempotency, stale sweep, MT stress
//   Suite 6: Packed prefill seg_idx=0..C-1 anchor capture (plan_packed_conveyor_batches_agx & suffix_batch)
//   Suite 7: /health 256 B Bloom cache_digest export + eviction + conv_nvme_cache_status_agx() + parked donor LCP

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/merkle_cursor.hpp"
#include "strata/agx/prefill_conveyor_pp4_agx.hpp"
#include "strata/agx/sparse_gdn_anchors.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/prefill/suffix_batch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

std::array<int64_t, 18> make_geom() {
    return {4096, 40, 4, 128, 32, 32, 4, 8192, 4096, 32, 4, 128, 4, 128, 4, 4, 256, 1024};
}

std::vector<uint8_t> make_realistic_gdn_fp32(size_t n_bytes, uint32_t seed) {
    const size_t n_floats = n_bytes / sizeof(float);
    std::vector<uint8_t> buf(n_bytes, 0u);
    auto* f = reinterpret_cast<float*>(buf.data());
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_int_distribution<uint32_t> mant_dist(0u, 0x7FFFFFu);
    constexpr size_t kRowLen = 128u;
    const size_t n_rows = n_floats / kRowLen;
    for (size_t row = 0u; row < n_rows; ++row) {
        if (u01(rng) < 0.55f) continue;
        const uint32_t base_exp = 122u + (static_cast<uint32_t>(row) & 3u);
        for (size_t col = 0u; col < kRowLen; ++col) {
            const uint32_t sign = (rng() & 1u) << 31;
            const uint32_t exp = base_exp + (rng() % 3u);
            const uint32_t mant = mant_dist(rng) & ((row % 2u) == 0u ? 0x7F0000u : 0x7FFFFFu);
            const uint32_t bits = sign | (exp << 23) | mant;
            std::memcpy(&f[row * kRowLen + col], &bits, sizeof(float));
        }
    }
    // Inject tricky IEEE-754 bit patterns: -0.0, +0.0, subnormals, exact +/-1.0, max finite.
    if (n_floats >= 8u) {
        const uint32_t specials[8] = {
            0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
            0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
        };
        for (size_t i = 0u; i < 8u; ++i) {
            std::memcpy(&f[i], &specials[i], sizeof(uint32_t));
        }
    }
    return buf;
}

strata::agx::SparseGdnAnchorStagePayload make_stage_payload(uint32_t stage_idx, size_t gdn_bytes, uint32_t seed) {
    strata::agx::SparseGdnAnchorStagePayload p{};
    p.stage_idx = stage_idx;
    p.layer_lo = static_cast<int64_t>(stage_idx) * 10;
    p.layer_hi = p.layer_lo + 10;
    p.gdn_alloc = (stage_idx == 3u) ? 6 : 8;
    p.qsa_ord0 = static_cast<int64_t>(stage_idx) * 2;
    p.qsa_alloc = (stage_idx == 3u) ? 4 : 2;
    p.has_ple = (stage_idx == 0u);
    p.gdn_raw_bytes = gdn_bytes;
    p.gdn_compressed = false;
    p.gdn_blob = make_realistic_gdn_fp32(gdn_bytes, seed + stage_idx * 97u);
    if (p.has_ple) {
        p.ple.resize(288u << 10);
        for (size_t i = 0u; i < p.ple.size(); ++i) {
            p.ple[i] = static_cast<uint8_t>((seed + i * 13u) & 0xFFu);
        }
    }
    p.ple_prev = {static_cast<int32_t>(10000 + seed + stage_idx), static_cast<int32_t>(20000 + seed + stage_idx)};
    const size_t n_qsa = static_cast<size_t>(p.qsa_alloc);
    p.tails.resize(n_qsa * 3u * 128u * sizeof(float));
    p.dead.resize(n_qsa * 128u * sizeof(float));
    p.block_pos.resize(n_qsa * sizeof(int32_t));
    for (size_t i = 0u; i < p.tails.size(); ++i) p.tails[i] = static_cast<uint8_t>((seed + 1u + i * 7u) & 0xFFu);
    for (size_t i = 0u; i < p.dead.size(); ++i) p.dead[i] = static_cast<uint8_t>((seed + 3u + i * 11u) & 0xFFu);
    for (size_t i = 0u; i < p.block_pos.size(); ++i) p.block_pos[i] = static_cast<uint8_t>((seed + 5u + i) & 0xFFu);
    p.qsa_zs_tags.assign(n_qsa, static_cast<int>(1 + (stage_idx & 1u)));
    return p;
}

std::string extract_kv(const std::string& status, const std::string& key) {
    const std::string needle = key + "=";
    const size_t pos = status.find(needle);
    if (pos == std::string::npos) return {};
    const size_t val_start = pos + needle.size();
    const size_t end = status.find(' ', val_start);
    return end == std::string::npos ? status.substr(val_start) : status.substr(val_start, end - val_start);
}

// -------------------------------------------------------------------------------------------------
// Suite 1: SHA-256 Keying Determinism & Sensitivity
// -------------------------------------------------------------------------------------------------
void test_sha256_keying() {
    using namespace strata::agx;
    const auto geom = make_geom();
    std::vector<int32_t> toks32(4096u);
    std::vector<int64_t> toks64(4096u);
    for (size_t i = 0u; i < toks32.size(); ++i) {
        toks32[i] = static_cast<int32_t>(100 + (i * 31u) % 65521u);
        toks64[i] = static_cast<int64_t>(toks32[i]);
    }
    const std::vector<strata::core::ConversationImageKey> imgs = {
        {64, 0x1122334455667788ULL},
        {2048, 0xAABBCCDDEEFF0011ULL},
        {8192, 0x9999999999999999ULL},  // beyond L=4096 -> MUST be ignored for L=4096 key!
    };
    const std::vector<strata::core::ConversationImageKey> imgs_trimmed = {
        {64, 0x1122334455667788ULL},
        {2048, 0xAABBCCDDEEFF0011ULL},
    };
    const uint64_t layout4 = compute_stage_layout_hash({
        {0, 11, 8, 0, 3, true}, {11, 21, 8, 3, 2, false}, {21, 32, 8, 5, 3, false}, {32, 40, 6, 8, 2, false}
    });
    const uint64_t layout2 = compute_stage_layout_hash({
        {0, 20, 15, 0, 5, true}, {20, 40, 15, 5, 5, false}
    });

    const auto k_base = compute_sparse_gdn_anchor_key(
        toks32.data(), 4096u, imgs, geom, true, 0xCAFEBABEULL, 0x1234ULL, 0x5678ULL, 4u, layout4);
    const auto k_i64 = compute_sparse_gdn_anchor_key(
        toks64.data(), 4096u, imgs_trimmed, geom, true, 0xCAFEBABEULL, 0x1234ULL, 0x5678ULL, 4u, layout4);
    CHECK(k_base == k_i64, "int32/int64 token keys and images past L_anchor match bit-for-bit");
    CHECK(k_base.to_hex().size() == 64u, "SHA-256 hex digest is 64 chars");
    CHECK(k_base.bloom_key().rfind("gdn_anc_", 0) == 0 && k_base.bloom_key().size() == 24u,
          "bloom_key has gdn_anc_ prefix + 16 hex chars");

    // 1-token flip
    auto toks_flip = toks32;
    toks_flip[4095] ^= 1;
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks_flip.data(), 4096u, imgs, geom, true, 0xCAFEBABEULL, 0x1234ULL, 0x5678ULL, 4u, layout4),
          "single token flip changes SHA-256 key");

    // Image hash mismatch
    auto imgs_diff_hash = imgs_trimmed;
    imgs_diff_hash[1].hash ^= 1ULL;
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks32.data(), 4096u, imgs_diff_hash, geom, true, 0xCAFEBABEULL, 0x1234ULL, 0x5678ULL, 4u, layout4),
          "image hash mismatch changes SHA-256 key");

    // Image start position mismatch
    auto imgs_diff_pos = imgs_trimmed;
    imgs_diff_pos[0].start = 65;
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks32.data(), 4096u, imgs_diff_pos, geom, true, 0xCAFEBABEULL, 0x1234ULL, 0x5678ULL, 4u, layout4),
          "image start position mismatch changes SHA-256 key");

    // Geometry mismatch
    auto geom2 = geom;
    geom2[1] = 48;
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks32.data(), 4096u, imgs, geom2, true, 0xCAFEBABEULL, 0x1234ULL, 0x5678ULL, 4u, layout4),
          "geometry mismatch changes SHA-256 key");

    // cvec bool toggle & cvec_digest mismatch
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks32.data(), 4096u, imgs, geom, false, 0xCAFEBABEULL, 0x1234ULL, 0x5678ULL, 4u, layout4),
          "cvec bool toggle changes SHA-256 key");
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks32.data(), 4096u, imgs, geom, true, 0xDEAD0001ULL, 0x1234ULL, 0x5678ULL, 4u, layout4),
          "cvec digest mismatch changes SHA-256 key");

    // loop_key mismatch
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks32.data(), 4096u, imgs, geom, true, 0xCAFEBABEULL, 0x9999ULL, 0x5678ULL, 4u, layout4),
          "loop_key mismatch changes SHA-256 key");

    // lora_key mismatch
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks32.data(), 4096u, imgs, geom, true, 0xCAFEBABEULL, 0x1234ULL, 0x9999ULL, 4u, layout4),
          "lora_key mismatch changes SHA-256 key");

    // stage_layout / PP partition mismatch
    CHECK(k_base != compute_sparse_gdn_anchor_key(
              toks32.data(), 4096u, imgs, geom, true, 0xCAFEBABEULL, 0x1234ULL, 0x5678ULL, 2u, layout2),
          "PP2 vs PP4 stage layout changes SHA-256 key");

    std::printf("[PASS] Suite 1: SHA-256 anchor keying determinism & full sensitivity\n");
}

// -------------------------------------------------------------------------------------------------
// Suite 2: Chunk-Boundary Snapping (K_anchor = 4096, NEVER split mid-chunk!)
// -------------------------------------------------------------------------------------------------
void test_chunk_boundary_snapping() {
    using namespace strata::agx;
    CHECK(sparse_gdn_anchor_align_stride(4096, 4, 2048) == 4096, "default stride 4096 stays 4096");
    CHECK(sparse_gdn_anchor_align_stride(3000, 4, 2048) == 4096, "non-chunk stride 3000 aligns up to 4096");
    CHECK(sparse_gdn_anchor_align_stride(1024, 4, 2048) == 2048, "sub-chunk stride 1024 clamps to 2048");
    CHECK(sparse_gdn_anchor_align_stride(0, 4, 2048) == 4096, "zero stride defaults to 4096");

    CHECK(!sparse_gdn_anchor_is_boundary(0, 4096, 4, 2048), "0 is not a boundary");
    CHECK(!sparse_gdn_anchor_is_boundary(-4096, 4096, 4, 2048), "negative is not a boundary");
    CHECK(!sparse_gdn_anchor_is_boundary(2048, 4096, 4, 2048), "2048 is not a 4096 boundary");
    CHECK(!sparse_gdn_anchor_is_boundary(4095, 4096, 4, 2048), "4095 rejected");
    CHECK(!sparse_gdn_anchor_is_boundary(4097, 4096, 4, 2048), "4097 rejected");
    CHECK(sparse_gdn_anchor_is_boundary(4096, 4096, 4, 2048), "4096 accepted");
    CHECK(!sparse_gdn_anchor_is_boundary(6144, 4096, 4, 2048), "6144 rejected");
    CHECK(sparse_gdn_anchor_is_boundary(8192, 4096, 4, 2048), "8192 accepted");
    CHECK(sparse_gdn_anchor_is_boundary(16384, 4096, 4, 2048), "16384 accepted");

    CHECK(sparse_gdn_anchor_snap_down(0, 4096, 4, 2048) == 0, "snap_down(0)==0");
    CHECK(sparse_gdn_anchor_snap_down(4095, 4096, 4, 2048) == 0, "snap_down(4095)==0");
    CHECK(sparse_gdn_anchor_snap_down(4096, 4096, 4, 2048) == 4096, "snap_down(4096)==4096");
    CHECK(sparse_gdn_anchor_snap_down(18500, 4096, 4, 2048) == 16384, "snap_down(18500)==16384");
    CHECK(sparse_gdn_anchor_snap_down(65536, 4096, 4, 2048) == 65536, "snap_down(65536)==65536");

    CHECK(!sparse_gdn_anchor_has_boundary_in_range(0, 4095, 4096, 4, 2048), "(0, 4095] has no 4096 boundary");
    CHECK(sparse_gdn_anchor_has_boundary_in_range(0, 4096, 4096, 4, 2048), "(0, 4096] has 4096 boundary");
    CHECK(!sparse_gdn_anchor_has_boundary_in_range(4096, 4095, 4096, 4, 2048), "(4096, 8191] has no boundary");
    CHECK(sparse_gdn_anchor_has_boundary_in_range(4096, 4096, 4096, 4, 2048), "(4096, 8192] has 8192 boundary");

    std::printf("[PASS] Suite 2: Chunk-boundary snapping (K_anchor=4096, idx_block=4, chunk=2048)\n");
}

// -------------------------------------------------------------------------------------------------
// Suite 3: 16T Lossless Fp32ExpSplitLz4 (mode=2 ONLY) Bit-Exact Round-Trip of ALL 5 States
// -------------------------------------------------------------------------------------------------
void test_lossless_mode2_all5_states_roundtrip() {
    using namespace strata::agx;
    SparseGdnAnchorConfig cfg{};
    cfg.max_bytes = size_t(512) << 20;
    cfg.host_ram_floor_bytes = 0u;
    cfg.lz4_threads = 8u;
    SparseGdnAnchorTable table(cfg);

    // 4-stage PP4 realistic GDN sizing (~4 MiB per stage = 16 MiB total for fast CI while exercising multi-stripe 16T LZ4).
    constexpr size_t kStageGdnBytes = size_t(4) << 20;
    std::array<SparseGdnAnchorStagePayload, 4> orig;
    for (uint32_t s = 0u; s < 4u; ++s) {
        orig[s] = make_stage_payload(s, kStageGdnBytes, 42u + s);
    }

    std::vector<int32_t> toks(8192u, 7);
    const auto key = compute_sparse_gdn_anchor_key(toks.data(), 8192u, {}, make_geom(), true, 1ULL, 0ULL, 0ULL, 4u, 99ULL);

    for (uint32_t s = 0u; s < 4u; ++s) {
        const auto rc = table.submit_stage(key, 8192, s, 4u, "tok_test_8192", orig[s], false);
        if (s < 3u) {
            CHECK(rc == SparseAnchorSubmitResult::Staged, "stage < P-1 stays Staged");
        } else {
            CHECK(rc == SparseAnchorSubmitResult::Published, "stage P-1 publishes atomically");
        }
    }

    auto entry = table.lookup(key);
    CHECK(entry != nullptr && entry->stages.size() == 4u, "published 4-stage anchor found");
    size_t comp_gdn_total = 0u;
    for (uint32_t s = 0u; s < 4u; ++s) {
        CHECK(entry->stages[s].gdn_compressed, "realistic GDN compressed with Fp32ExpSplitLz4 mode=2");
        CHECK(entry->stages[s].gdn_blob.size() < kStageGdnBytes, "compressed blob strictly smaller than raw FP32");
        comp_gdn_total += entry->stages[s].gdn_blob.size();
    }
    const double ratio = static_cast<double>(comp_gdn_total) / static_cast<double>(4u * kStageGdnBytes);
    CHECK(ratio < 0.80, "Fp32ExpSplitLz4 achieves meaningful compression ratio (< 0.80x)");

    std::vector<std::vector<uint8_t>> decomp;
    std::string derr;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(entry->decompress_all_stages(8u, decomp, derr) && derr.empty(), "16T parallel decompress succeeds");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(decomp.size() == 4u, "decompressed all 4 stages");

    // Bit-exact memcmp == 0 across ALL 5 recurrent states + ple_prev[2] + qsa_zs_tags!
    for (uint32_t s = 0u; s < 4u; ++s) {
        CHECK(decomp[s].size() == orig[s].gdn_blob.size() &&
              std::memcmp(decomp[s].data(), orig[s].gdn_blob.data(), orig[s].gdn_blob.size()) == 0,
              "State 1 (z.gdn) bit-exact 0-ULP memcmp==0");
        CHECK(entry->stages[s].ple == orig[s].ple, "State 2a (z.ple) bit-exact");
        CHECK(entry->stages[s].ple_prev == orig[s].ple_prev, "State 2b (ple_prev[2]) exact");
        CHECK(entry->stages[s].tails == orig[s].tails, "State 3 (z.tails) bit-exact");
        CHECK(entry->stages[s].dead == orig[s].dead, "State 4 (z.dead) bit-exact");
        CHECK(entry->stages[s].block_pos == orig[s].block_pos, "State 5 (z.block_pos) bit-exact");
        CHECK(entry->stages[s].qsa_zs_tags == orig[s].qsa_zs_tags, "qsa_zs_tags preserved exact");
    }

    // Hard ban check: mutating mode byte from 2 (Fp32ExpSplitLz4) to 1 (Bf16ExpSplitLz4) or 3 (FP8) MUST be rejected!
    std::vector<uint8_t> tampered_bf16 = entry->stages[0].gdn_blob;
    tampered_bf16[5] = static_cast<uint8_t>(strata::core::GdnCompressMode::Bf16ExpSplitLz4);
    std::vector<uint8_t> bad_out;
    std::string bad_err;
    CHECK(!sparse_anchor_decompress_gdn_lossless(
              tampered_bf16.data(), tampered_bf16.size(), kStageGdnBytes, 4u, bad_out, bad_err),
          "BF16 mode=1 blob strictly rejected");
    tampered_bf16[5] = 3u;  // hypothetical FP8
    CHECK(!sparse_anchor_decompress_gdn_lossless(
              tampered_bf16.data(), tampered_bf16.size(), kStageGdnBytes, 4u, bad_out, bad_err),
          "FP8 mode=3 blob strictly rejected");

    // Pre-compressed payload with banned mode=1 MUST also be rejected by submit_stage()!
    SparseGdnAnchorStagePayload bad_payload = orig[0];
    bad_payload.gdn_compressed = true;
    bad_payload.gdn_blob = tampered_bf16;
    const auto bad_key = compute_sparse_gdn_anchor_key(toks.data(), 4096u, {}, make_geom(), true, 2ULL, 0ULL, 0ULL, 1u, 1ULL);
    CHECK(table.submit_stage(bad_key, 4096, 0u, 1u, "tok_bad", std::move(bad_payload), false) ==
              SparseAnchorSubmitResult::Invalid,
          "submit_stage rejects pre-compressed non-lossless blob");

    std::printf("[PASS] Suite 3: 16T lossless Fp32ExpSplitLz4 mode=2 bit-exact ALL 5 states (ratio=%.3f, 16 MiB decomp=%.2f ms)\n",
                ratio, ms);
}

// -------------------------------------------------------------------------------------------------
// Suite 4: LRU Cap (STRATA_GDN_ANCHOR_MAX_MIB) + HOST_RAM_FLOOR_MIB Eviction & Refusal
// -------------------------------------------------------------------------------------------------
void test_lru_cap_and_host_ram_floor() {
    using namespace strata::agx;
    std::atomic<uint64_t> sim_avail_ram{uint64_t(8192) << 20};  // start with 8 GiB free

    // Each anchor ~1 MiB raw -> ~500-750 KiB compressed. Set cap = 2 MiB so <=2-3 anchors fit.
    SparseGdnAnchorConfig cfg{};
    cfg.max_bytes = size_t(2) << 20;
    cfg.host_ram_floor_bytes = size_t(4096) << 20;  // 4 GiB low-RAM workstation floor
    cfg.lz4_threads = 4u;
    cfg.ram_probe_interval_ms = 0ULL;

    SparseGdnAnchorTable table(cfg);
    table.set_avail_ram_probe([&]() -> std::optional<uint64_t> {
        return sim_avail_ram.load(std::memory_order_acquire);
    });

    const auto geom = make_geom();
    auto make_key = [&](uint32_t id) {
        std::vector<int32_t> t(64u, static_cast<int32_t>(id + 1u));
        return compute_sparse_gdn_anchor_key(t.data(), t.size(), {}, geom, true, 0ULL, 0ULL, 0ULL, 1u, 1ULL);
    };

    // Insert A, B, touch A (so B becomes LRU), then insert C & D until budget evicts B before A!
    const auto kA = make_key(1);
    const auto kB = make_key(2);
    const auto kC = make_key(3);
    const auto kD = make_key(4);
    const auto kE = make_key(5);

    constexpr size_t kRawBytes = size_t(1536) << 10;  // 1.5 MiB raw -> ~0.75-1.0 MiB compressed
    CHECK(table.submit_stage(kA, 4096, 0u, 1u, "tok_A", make_stage_payload(0u, kRawBytes, 11u)) ==
              SparseAnchorSubmitResult::Published, "insert A ok");
    CHECK(table.submit_stage(kB, 8192, 0u, 1u, "tok_B", make_stage_payload(0u, kRawBytes, 22u)) ==
              SparseAnchorSubmitResult::Published, "insert B ok");
    // Promote A to MRU; B is now LRU.
    CHECK(table.lookup(kA) != nullptr, "lookup A promotes to MRU");
    CHECK(table.submit_stage(kC, 12288, 0u, 1u, "tok_C", make_stage_payload(0u, kRawBytes, 33u)) ==
              SparseAnchorSubmitResult::Published, "insert C triggers LRU eviction");
    CHECK(!table.contains(kB), "LRU victim B was evicted first");
    CHECK(table.contains(kA) && table.contains(kC), "MRU A and newly inserted C survive");
    CHECK(table.stats().used_bytes <= cfg.max_bytes, "used_bytes strictly <= max_bytes cap");
    CHECK(table.stats().evictions_lru >= 1ULL, "LRU eviction counter incremented");

    // Simulate tight host RAM pressure: available host RAM drops to 4096 MiB - 1 MiB (breaching 4096 MiB floor!).
    sim_avail_ram.store((uint64_t(4096) << 20) - (uint64_t(1) << 20), std::memory_order_release);
    const size_t freed = table.enforce_host_ram_floor(/*force_probe=*/true);
    CHECK(freed >= (size_t(1) << 20), "enforce_host_ram_floor reclaimed >= deficit bytes");
    CHECK(table.stats().evictions_ram_floor >= 1ULL, "ram_floor eviction counter incremented");

    // Simulate severe RAM pressure (3000 MiB free < 4096 MiB floor): new insert MUST be refused!
    sim_avail_ram.store(uint64_t(3000) << 20, std::memory_order_release);
    const auto r_refuse = table.submit_stage(kD, 16384, 0u, 1u, "tok_D", make_stage_payload(0u, kRawBytes, 44u));
    CHECK(r_refuse == SparseAnchorSubmitResult::RejectedRamFloor, "insert refused when host RAM < floor");
    CHECK(table.stats().entries == 0u && table.stats().used_bytes == 0u,
          "all existing anchors evicted under severe host RAM floor pressure");
    CHECK(table.stats().rejects_ram_floor >= 1ULL, "rejects_ram_floor counter incremented");

    // Oversized single entry > max_bytes MUST be rejected cleanly!
    sim_avail_ram.store(uint64_t(16384) << 20, std::memory_order_release);
    const auto r_big = table.submit_stage(kE, 20480, 0u, 1u, "tok_E", make_stage_payload(0u, size_t(8) << 20, 55u));
    CHECK(r_big == SparseAnchorSubmitResult::RejectedBudget, "entry > max_bytes rejected cleanly");
    CHECK(table.stats().rejects_budget >= 1ULL, "rejects_budget counter incremented");

    std::printf("[PASS] Suite 4: LRU cap (STRATA_GDN_ANCHOR_MAX_MIB) & HOST_RAM_FLOOR_MIB eviction/refusal\n");
}

// -------------------------------------------------------------------------------------------------
// Suite 5: Atomic stages_done == P Publication Latch & Multi-Threaded Concurrency Torture
// -------------------------------------------------------------------------------------------------
void test_atomic_stages_done_latch() {
    using namespace strata::agx;
    SparseGdnAnchorConfig cfg{};
    cfg.max_bytes = size_t(256) << 20;
    cfg.host_ram_floor_bytes = 0u;
    cfg.lz4_threads = 4u;
    SparseGdnAnchorTable table(cfg);

    const auto geom = make_geom();
    std::vector<int32_t> toks(4096u, 42);
    const auto key = compute_sparse_gdn_anchor_key(toks.data(), 4096u, {}, geom, true, 0ULL, 0ULL, 0ULL, 4u, 77ULL);
    constexpr size_t kGdn = size_t(512) << 10;

    // Submit out-of-order: 3, 1, 0 -> MUST NOT be visible to readers until stage 2 arrives!
    CHECK(table.submit_stage(key, 4096, 3u, 4u, "tok_pp4", make_stage_payload(3u, kGdn, 3u)) ==
              SparseAnchorSubmitResult::Staged, "stage 3 staged");
    CHECK(table.lookup(key) == nullptr, "invisible at stages_done==1/4");

    // Duplicate stage 3 submission MUST NOT prematurely bump stages_done!
    CHECK(table.submit_stage(key, 4096, 3u, 4u, "tok_pp4", make_stage_payload(3u, kGdn, 3u)) ==
              SparseAnchorSubmitResult::Staged, "duplicate stage 3 is idempotent");
    CHECK(table.lookup(key) == nullptr, "still invisible after duplicate stage 3");

    CHECK(table.submit_stage(key, 4096, 1u, 4u, "tok_pp4", make_stage_payload(1u, kGdn, 1u)) ==
              SparseAnchorSubmitResult::Staged, "stage 1 staged");
    CHECK(table.lookup(key) == nullptr, "invisible at stages_done==2/4");

    CHECK(table.submit_stage(key, 4096, 0u, 4u, "tok_pp4", make_stage_payload(0u, kGdn, 0u)) ==
              SparseAnchorSubmitResult::Staged, "stage 0 staged");
    CHECK(table.lookup(key) == nullptr, "invisible at stages_done==3/4");

    // Final missing stage 2 -> atomically publishes!
    CHECK(table.submit_stage(key, 4096, 2u, 4u, "tok_pp4", make_stage_payload(2u, kGdn, 2u)) ==
              SparseAnchorSubmitResult::Published, "stage 2 triggers atomic stages_done==4 publish");
    auto got = table.lookup(key);
    CHECK(got != nullptr && got->stages.size() == 4u && table.stats().pending_groups == 0u,
          "published anchor complete with 0 lingering pending groups");
    for (uint32_t s = 0u; s < 4u; ++s) {
        CHECK(got->stages[s].stage_idx == s, "each stage payload lands at its exact stage_idx");
    }

    // Abort / stale pending cleanup (simulating cancelled PP4 prefills):
    for (uint32_t i = 0u; i < 80u; ++i) {
        std::vector<int32_t> t(64u, static_cast<int32_t>(5000 + i));
        const auto pk = compute_sparse_gdn_anchor_key(t.data(), 64u, {}, geom, false, 0ULL, 0ULL, 0ULL, 4u, 77ULL);
        (void) table.submit_stage(pk, 4096, 0u, 4u, "tok_stale", make_stage_payload(0u, 16384u, i));
    }
    CHECK(table.stats().pending_groups <= SparseGdnAnchorTable::kMaxPendingGroups,
          "incomplete pending staging groups strictly bounded (zero leak)");
    CHECK(table.clear_pending() > 0u && table.stats().pending_groups == 0u,
          "clear_pending() reclaims all incomplete staging groups");

    // 4-stage concurrent thread torture across 12 keys: exactly 1 thread sees Published per key!
    std::atomic<int> total_published{0};
    constexpr int kKeys = 12;
    std::vector<SparseGdnAnchorKey> mt_keys;
    for (int k = 0; k < kKeys; ++k) {
        std::vector<int32_t> t(128u, 9000 + k);
        mt_keys.push_back(compute_sparse_gdn_anchor_key(t.data(), t.size(), {}, geom, true, 0ULL, 0ULL, 0ULL, 4u, 77ULL));
    }
    std::vector<std::thread> threads;
    for (uint32_t s = 0u; s < 4u; ++s) {
        threads.emplace_back([&, s]() {
            for (int k = 0; k < kKeys; ++k) {
                const auto r = table.submit_stage(mt_keys[static_cast<size_t>(k)], 4096, s, 4u,
                                                  "tok_mt_" + std::to_string(k),
                                                  make_stage_payload(s, 32768u, static_cast<uint32_t>(k * 10 + s)));
                if (r == SparseAnchorSubmitResult::Published) total_published.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(total_published.load() == kKeys, "exactly 1 thread publishes each 4-stage key under concurrent submission");
    for (int k = 0; k < kKeys; ++k) {
        CHECK(table.contains(mt_keys[static_cast<size_t>(k)]), "all 12 concurrent PP4 anchors committed");
    }

    std::printf("[PASS] Suite 5: Atomic stages_done==P PP4 publication latch & 4T concurrent torture\n");
}

// -------------------------------------------------------------------------------------------------
// Suite 6: Packed Prefill seg_idx=0..C-1 Anchor Capture (Packed Conveyor + Suffix Batch)
// -------------------------------------------------------------------------------------------------
void test_packed_multi_segment_capture() {
    using namespace strata::agx;
    SparseGdnAnchorConfig cfg{};
    cfg.max_bytes = size_t(256) << 20;
    cfg.host_ram_floor_bytes = 0u;
    cfg.lz4_threads = 4u;
    SparseGdnAnchorTable table(cfg);

    const auto geom = make_geom();
    // 6 multi-agent segments sharing a 4096-token root prefix, each with distinct suffixes:
    //   seg 0: pos0=0,    n=8192  -> boundaries at 4096, 8192
    //   seg 1: pos0=0,    n=6000  -> boundary at 4096 (NOT 6000!)
    //   seg 2: pos0=4096, n=4096  -> boundary at 8192
    //   seg 3: pos0=2048, n=2048  -> boundary at 4096
    //   seg 4: pos0=0,    n=3000  -> NO boundary (< 4096)
    //   seg 5: pos0=4096, n=8192  -> boundaries at 8192, 12288
    constexpr size_t kSegs = 6u;
    const std::vector<int64_t> seg_pos0 = {0, 0, 4096, 2048, 0, 4096};
    const std::vector<int64_t> seg_lens = {8192, 6000, 4096, 2048, 3000, 8192};
    std::vector<std::vector<int64_t>> full_prompts(kSegs);
    for (size_t s = 0u; s < kSegs; ++s) {
        const size_t total_len = static_cast<size_t>(seg_pos0[s] + seg_lens[s]);
        full_prompts[s].resize(total_len);
        for (size_t i = 0u; i < total_len; ++i) {
            // Distinct per segment after token 1024 so every segment produces its own unique SHA-256!
            full_prompts[s][i] = (i < 1024u) ? static_cast<int64_t>(i + 1u)
                                             : static_cast<int64_t>(100000u * (s + 1u) + i);
        }
    }

    // 1. Test multi-stage packed conveyor (PP4, pack_cap=2048) across ALL seg_idx=0..5!
    const auto packed_batches = plan_packed_conveyor_batches_agx(seg_lens, seg_pos0, 2048);
    CHECK(!packed_batches.empty(), "plan_packed_conveyor_batches_agx produced batches");

    for (const auto& sb : packed_batches) {
        for (uint32_t stage_i = 0u; stage_i < 4u; ++stage_i) {
            const bool ok = sparse_gdn_anchor_dispatch_packed_slices(
                sb.slices, 4096, 4,
                [&](size_t, size_t seg_idx, int64_t done_s) -> bool {
                    const auto& fp = full_prompts[seg_idx];
                    const auto key = compute_sparse_gdn_anchor_key(
                        fp.data(), static_cast<size_t>(done_s), {}, geom, true, 0ULL, 0ULL, 0ULL, 4u, 85ULL);
                    const std::string tkey = sparse_gdn_anchor_token_bloom_key(fp.data(), static_cast<size_t>(done_s));
                    (void) table.submit_stage(
                        key, done_s, stage_i, 4u, tkey,
                        make_stage_payload(stage_i, 32768u, static_cast<uint32_t>(seg_idx * 100u + stage_i)),
                        /*from_packed_prefill=*/true);
                    return true;
                });
            CHECK(ok, "packed slice anchor dispatch ok");
        }
    }

    auto has_anchor = [&](size_t seg_idx, int64_t L) -> bool {
        const auto& fp = full_prompts[seg_idx];
        const auto key = compute_sparse_gdn_anchor_key(
            fp.data(), static_cast<size_t>(L), {}, geom, true, 0ULL, 0ULL, 0ULL, 4u, 85ULL);
        return table.contains(key);
    };

    CHECK(has_anchor(0, 4096) && has_anchor(0, 8192), "seg 0 captured at 4096 & 8192");
    CHECK(has_anchor(1, 4096), "seg 1 (follower!) captured at 4096");
    CHECK(!has_anchor(1, 6000), "seg 1 non-boundary 6000 NOT captured");
    CHECK(has_anchor(2, 8192), "seg 2 (follower starting at 4096!) captured at 8192");
    CHECK(has_anchor(3, 4096), "seg 3 (follower starting at 2048!) captured at 4096");
    CHECK(!has_anchor(4, 3000), "seg 4 (<4096) NOT captured");
    CHECK(has_anchor(5, 8192) && has_anchor(5, 12288), "seg 5 (follower!) captured at 8192 & 12288");
    CHECK(table.stats().entries == 7u, "exact 7 multi-agent anchors published across seg_idx=0..5");
    CHECK(table.stats().packed_seg_captures == 7u * 4u, "packed_seg_captures counts all 7*4 stage captures");

    // 2. Also verify suffix_batch_pack_groups (single-stage P=1) fires for all followers seg_idx=0..C-1!
    SparseGdnAnchorTable sb_table(cfg);
    const auto sb_batches = strata::prefill::suffix_batch_pack_groups(seg_lens, seg_pos0, 2048);
    for (const auto& sb : sb_batches) {
        const bool ok = sparse_gdn_anchor_dispatch_packed_slices(
            sb.slices, 4096, 4,
            [&](size_t, size_t seg_idx, int64_t done_s) -> bool {
                const auto& fp = full_prompts[seg_idx];
                const auto key = compute_sparse_gdn_anchor_key(
                    fp.data(), static_cast<size_t>(done_s), {}, geom, true, 0ULL, 0ULL, 0ULL, 1u, 11ULL);
                (void) sb_table.submit_stage(
                    key, done_s, 0u, 1u, "tok_sb", make_stage_payload(0u, 32768u, static_cast<uint32_t>(seg_idx)), true);
                return true;
            });
        CHECK(ok, "suffix_batch slice anchor dispatch ok");
    }
    CHECK(sb_table.stats().entries == 7u, "suffix_batch also captures exact 7 anchors across seg_idx=0..5");

    std::printf("[PASS] Suite 6: Packed prefill seg_idx=0..C-1 anchor capture (packed conveyor + suffix_batch)\n");
}

// -------------------------------------------------------------------------------------------------
// Suite 7: /health 256 B Bloom cache_digest Export + Eviction + Parked Donor LCP
// -------------------------------------------------------------------------------------------------
void test_bloom_digest_export_and_parked_donor() {
    using namespace strata::agx;
    auto& tbl = conv_sparse_gdn_anchors_agx();
    auto& idx = conv_tier0_index_agx();
    tbl.clear();
    idx.clear();
    // Suite 7 tests Bloom export directly even when STRATA_GDN_ANCHOR_BLOOM_EXPORT defaults OFF.
    tbl.set_bloom_hooks(
        [](const std::string& k) { conv_tier0_index_agx().register_cache_key(k); },
        [](const std::string& k) { (void) conv_tier0_index_agx().evict_cache_key(k, true); });

    SparseGdnAnchorConfig cfg{};
    cfg.max_bytes = size_t(64) << 20;
    cfg.host_ram_floor_bytes = 0u;
    cfg.lz4_threads = 4u;
    tbl.reconfigure(cfg);

    const auto geom = make_geom();
    std::vector<int32_t> prefix(8192u);
    for (size_t i = 0u; i < prefix.size(); ++i) prefix[i] = static_cast<int32_t>(700 + i);
    const auto key = compute_sparse_gdn_anchor_key(prefix.data(), 4096u, {}, geom, true, 0ULL, 0ULL, 0ULL, 1u, 55ULL);
    const std::string tkey = sparse_gdn_anchor_token_bloom_key(prefix.data(), 4096u);

    const uint64_t ep0 = idx.epoch();
    CHECK(tbl.submit_stage(key, 4096, 0u, 1u, tkey, make_stage_payload(0u, 65536u, 99u)) ==
              SparseAnchorSubmitResult::Published, "global singleton anchor publish ok");
    CHECK(idx.epoch() > ep0, "publishing anchor bumps /health Bloom cache_epoch");

    const std::string st = conv_nvme_cache_status_agx();
    const std::string hex = extract_kv(st, "cache_digest");
    CHECK(hex.size() == 512u, "conv_nvme_cache_status_agx emits 512-hex (256 B) cache_digest");
    strata::core::SharedKvTier0Index::CacheDigestBloom256 bloom{};
    CHECK(strata::core::SharedKvTier0Index::CacheDigestBloom256::from_hex(hex, bloom), "cache_digest parses cleanly");
    CHECK(bloom.may_contain(key.bloom_key()), "Bloom digest contains anchor bloom_key");
    CHECK(bloom.may_contain(tkey), "Bloom digest contains anchor token_prefix_key");
    CHECK(extract_kv(st, "gdn_anchors") == "1", "conv_nvme_cache_status_agx reports gdn_anchors=1");
    CHECK(extract_kv(st, "gdn_anchor_captures") == "1", "conv_nvme_cache_status_agx reports gdn_anchor_captures=1");

    // Evicting the anchor MUST remove it from live Bloom and emit evicted_keys!
    (void) tbl.evict_bytes(size_t(64) << 20, /*ram_floor_reason=*/true);
    const std::string st_ev = conv_nvme_cache_status_agx();
    CHECK(extract_kv(st_ev, "gdn_anchors") == "0", "evicted anchor drops gdn_anchors to 0");
    CHECK(st_ev.find(key.bloom_key()) != std::string::npos, "evicted anchor key reported in evicted_keys=");

    // Verify ConversationCache::best_sparse_anchor_donor finds a parked 8192-tok conversation for a
    // prompt branching at token 5000 (matching anchor at 4096) while respecting image boundaries!
    strata::core::ConversationCache cache(size_t(256) << 20, 4u, 1);
    strata::core::SavedConversation parked;
    parked.geometry = geom;
    parked.cvec = true;
    parked.live.ids = prefix;
    parked.live.imgs = {{100, 0xAAAAULL}, {4500, 0xBBBBULL}};
    CHECK(cache.put(std::move(parked)), "parked conversation stored in L2 cache");

    // Re-insert anchor at 4096
    CHECK(tbl.submit_stage(key, 4096, 0u, 1u, tkey, make_stage_payload(0u, 65536u, 99u)) ==
              SparseAnchorSubmitResult::Published, "re-insert anchor at 4096");

    std::vector<int64_t> branch_prompt(6000u);
    for (size_t i = 0u; i < 5000u; ++i) branch_prompt[i] = prefix[i];
    for (size_t i = 5000u; i < 6000u; ++i) branch_prompt[i] = static_cast<int64_t>(999999 + i);
    const std::vector<strata::core::ConversationImageKey> branch_imgs = {{100, 0xAAAAULL}, {4500, 0xCCCCULL}};

    // Upstream best() returns 0 because parked.live is 8192 > 5000 and has no checkpoint at 4096!
#ifdef STRATA_WITH_LOOP
    CHECK(cache.best(branch_prompt, branch_imgs, true, 0ULL).tokens == 0, "upstream best() misses un-checkpointed branch");
    const auto donor = cache.best_sparse_anchor_donor(
        branch_prompt, branch_imgs, true, 0ULL,
        [&](int64_t lcp, size_t donor_stages, int64_t best_so_far) -> int64_t {
            if (donor_stages != 1u) return 0;
            for (int64_t L = sparse_gdn_anchor_snap_down(lcp, 4096, 4); L > best_so_far; L -= 4096) {
                const auto k = compute_sparse_gdn_anchor_key(
                    branch_prompt.data(), static_cast<size_t>(L), {}, geom, true, 0ULL, 0ULL, 0ULL, 1u, 55ULL);
                if (tbl.lookup(k) != nullptr) return L;
            }
            return 0;
        });
#else
    CHECK(cache.best(branch_prompt, branch_imgs, true).tokens == 0, "upstream best() misses un-checkpointed branch");
    const auto donor = cache.best_sparse_anchor_donor(
        branch_prompt, branch_imgs, true,
        [&](int64_t lcp, size_t donor_stages, int64_t best_so_far) -> int64_t {
            if (donor_stages != 1u) return 0;
            for (int64_t L = sparse_gdn_anchor_snap_down(lcp, 4096, 4); L > best_so_far; L -= 4096) {
                const auto k = compute_sparse_gdn_anchor_key(
                    branch_prompt.data(), static_cast<size_t>(L), {}, geom, true, 0ULL, 0ULL, 0ULL, 1u, 55ULL);
                if (tbl.lookup(k) != nullptr) return L;
            }
            return 0;
        });
#endif
    CHECK(donor.tokens == 4096, "best_sparse_anchor_donor matches 4096 anchor despite image mismatch at 4500");

    // Now flip image at pos 100 -> LCP clips to 100 -> MUST NOT match 4096!
    const std::vector<strata::core::ConversationImageKey> bad_imgs = {{100, 0xDEADULL}};
#ifdef STRATA_WITH_LOOP
    const auto donor_bad = cache.best_sparse_anchor_donor(
        branch_prompt, bad_imgs, true, 0ULL,
        [&](int64_t lcp, size_t, int64_t) -> int64_t { return sparse_gdn_anchor_snap_down(lcp, 4096, 4); });
#else
    const auto donor_bad = cache.best_sparse_anchor_donor(
        branch_prompt, bad_imgs, true,
        [&](int64_t lcp, size_t, int64_t) -> int64_t { return sparse_gdn_anchor_snap_down(lcp, 4096, 4); });
#endif
    CHECK(donor_bad.tokens == 0, "image mismatch at pos 100 clips LCP before 4096 (fail-closed)");

    tbl.clear();
    idx.clear();
    std::printf("[PASS] Suite 7: /health Bloom cache_digest export/eviction + parked donor LCP matching\n");
}

}  // namespace

int main() {
    test_sha256_keying();
    test_chunk_boundary_snapping();
    test_lossless_mode2_all5_states_roundtrip();
    test_lru_cap_and_host_ram_floor();
    test_atomic_stages_done_latch();
    test_packed_multi_segment_capture();
    test_bloom_digest_export_and_parked_donor();
    if (g_failures != 0) {
        std::fprintf(stderr, "agx_sparse_gdn_anchors_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL 7 SUITES PASSED (agx_sparse_gdn_anchors_test)\n");
    return 0;
}
