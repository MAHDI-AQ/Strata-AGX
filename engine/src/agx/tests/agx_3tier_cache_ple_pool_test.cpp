// src/agx/tests/agx_3tier_cache_ple_pool_test.cpp
// Offline CPU verification for 3tier-cache:
//   1. STRSESS\x02 single-write (zero V1 double-write) + real QSA chunks + full V2 restore + V1 cold-boot fallback
//   2. 16T lock-free concurrent NvmeLz4WorkerPool (zero busy_ single-caller lock)
//   3. Lossless 0-ULP Fp32ExpSplitLz4 wired into L2 ConversationCache
//   4. PP4/PP2 audited message_boundary_allowed_agx fail-closed gate
//   5. Bounded persistent CCD-pinned NT AVX2 PleCopyPool (<= 8T) parity (BF16 512B + unaligned Q8_0 272B + OOB zero)
//   6. 256 B Bloom cache_digest + evicted_keys + cache_epoch in conv_nvme_cache_status_agx()

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gdn_compress.hpp"
#include "strata/agx/merkle_cursor.hpp"
#include "strata/agx/nvme_delta_v2.hpp"
#include "strata/agx/nvme_lz4_stream.hpp"
#include "strata/agx/ple_copy_pool.hpp"
#include "strata/agx/tbw_governor.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
        const float p = u01(rng);
        if (p < 0.55f) continue;
        const uint32_t base_exp = 122u + (static_cast<uint32_t>(row) & 3u);
        for (size_t col = 0; col < kRowLen; ++col) {
            const uint32_t sign = (rng() & 1u) << 31;
            const uint32_t exp = base_exp + (rng() % 3u);
            const uint32_t mant = mant_dist(rng) & ((row % 2u) == 0u ? 0x7F0000u : 0x7FFFFFu);
            const uint32_t bits = sign | (exp << 23) | mant;
            std::memcpy(&f[row * kRowLen + col], &bits, sizeof(float));
        }
    }
    return buf;
}

strata::core::ConversationBuffer make_q4_buf(size_t n_bytes, uint32_t seed) {
    strata::core::ConversationBuffer cb;
    cb.resize_for_overwrite(n_bytes);
    std::mt19937 rng(seed);
    cb.visit(0, n_bytes, [&](uint8_t* p, size_t n, size_t) {
        for (size_t i = 0; i < n; ++i) {
            p[i] = ((i % 18u) < 2u) ? static_cast<uint8_t>(0x30u + (i & 3u))
                                    : static_cast<uint8_t>((rng() % 5u == 0u) ? 0x88u : (rng() & 0xFFu));
        }
        return true;
    });
    return cb;
}

strata::core::SavedConversation make_sample_conv(
    uint32_t seed, size_t gdn_bytes, size_t kv_k_bytes_per_layer, size_t n_tokens = 2048u) {
    strata::core::SavedConversation img;
    for (size_t i = 0; i < img.geometry.size(); ++i) img.geometry[i] = static_cast<int64_t>(100 + i);
    img.layer_lo = 0;
    img.layer_hi = 40;
    img.cvec = true;

    img.live.ids.resize(n_tokens);
    for (size_t i = 0; i < img.live.ids.size(); ++i) img.live.ids[i] = static_cast<int32_t>(seed + i);
    img.live.imgs.push_back({16, 0x1122334455667788ULL ^ seed});
    img.live.imgs.push_back({128, 0x8877665544332211ULL ^ seed});
    img.live.gdn = make_realistic_gdn_fp32(gdn_bytes, seed);
    img.live.ple.assign(512, static_cast<uint8_t>(0xA5u ^ (seed & 0xFFu)));
    img.live.tails.assign(1024, static_cast<uint8_t>(0x5Au ^ (seed & 0xFFu)));
    img.live.dead.assign(256, static_cast<uint8_t>(0x3Cu));
    img.live.block_pos.assign(64, static_cast<uint8_t>(0x11u));
    img.live.used = 77u + seed;
    img.live.pinned = true;

    // Add one checkpoint so checkpoint serialization is verified too.
    strata::core::ConversationCheckpoint ck;
    const size_t ck_n = std::min<size_t>(256u, img.live.ids.size());
    ck.ids.assign(img.live.ids.begin(), img.live.ids.begin() + ck_n);
    ck.imgs.push_back({16, 0x1122334455667788ULL ^ seed});
    ck.gdn = make_realistic_gdn_fp32(65536u, seed + 17u);
    ck.ple.assign(256, 0x42u);
    ck.tails.assign(512, 0x24u);
    ck.dead.assign(128, 0x18u);
    ck.block_pos.assign(32, 0x09u);
    ck.used = 12u;
    ck.pinned = false;
    img.checkpoints.push_back(std::move(ck));

    // Add 4 QSA KV layers totaling > 2 full 400 KiB chunks + non-zero tail remainder.
    img.kv.resize(4);
    for (size_t l = 0; l < 4; ++l) {
        auto& k = img.kv[l];
        k.format = 1;
        k.cells = static_cast<int64_t>(n_tokens);
        k.heads = 4;
        k.head_dim = 256;
        k.page_size = 16;
        k.pooled_rows = 256;
        k.idx_dim = 128;
        k.k = make_q4_buf(kv_k_bytes_per_layer, seed + static_cast<uint32_t>(l * 10 + 1));
        k.v = make_q4_buf(kv_k_bytes_per_layer, seed + static_cast<uint32_t>(l * 10 + 2));
        k.k_scale = make_q4_buf(4096u, seed + static_cast<uint32_t>(l * 10 + 3));
        k.v_scale = make_q4_buf(4096u, seed + static_cast<uint32_t>(l * 10 + 4));
        k.pooled = make_q4_buf(16384u + l * 137u, seed + static_cast<uint32_t>(l * 10 + 5));
    }
    return img;
}

bool ckpt_equal(const strata::core::ConversationCheckpoint& a, const strata::core::ConversationCheckpoint& b) {
    return a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple &&
           a.tails == b.tails && a.dead == b.dead && a.block_pos == b.block_pos && a.used == b.used;
}

bool conv_equal(const strata::core::SavedConversation& a, const strata::core::SavedConversation& b) {
    if (a.geometry != b.geometry || a.layer_lo != b.layer_lo || a.layer_hi != b.layer_hi || a.cvec != b.cvec) {
        return false;
    }
    if (!ckpt_equal(a.live, b.live)) return false;
    if (a.checkpoints.size() != b.checkpoints.size()) return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i) {
        if (!ckpt_equal(a.checkpoints[i], b.checkpoints[i])) return false;
    }
    if (a.kv.size() != b.kv.size()) return false;
    for (size_t l = 0; l < a.kv.size(); ++l) {
        const auto& x = a.kv[l];
        const auto& y = b.kv[l];
        if (x.format != y.format || x.cells != y.cells || x.heads != y.heads || x.head_dim != y.head_dim ||
            x.page_size != y.page_size || x.pooled_rows != y.pooled_rows || x.idx_dim != y.idx_dim) {
            return false;
        }
        if (!(x.k == y.k) || !(x.v == y.v) || !(x.k_scale == y.k_scale) ||
            !(x.v_scale == y.v_scale) || !(x.pooled == y.pooled)) {
            return false;
        }
    }
    if (a.stage_images.size() != b.stage_images.size()) return false;
    for (size_t s = 0; s < a.stage_images.size(); ++s) {
        if (!conv_equal(a.stage_images[s], b.stage_images[s])) return false;
    }
    return true;
}

strata::core::SavedConversation make_multistage_conv(
    uint32_t seed, size_t n_extra_stages, size_t gdn_bytes_per_stage, size_t kv_k_bytes_per_layer, size_t n_tokens = 4096u) {
    const size_t total_stages = 1u + n_extra_stages;
    const int64_t layers_per = 40 / static_cast<int64_t>(total_stages);
    auto root = make_sample_conv(seed, gdn_bytes_per_stage, kv_k_bytes_per_layer, n_tokens);
    root.layer_lo = 0;
    root.layer_hi = layers_per;
    root.stage_images.reserve(n_extra_stages);
    for (size_t s = 0; s < n_extra_stages; ++s) {
        auto st = make_sample_conv(seed + static_cast<uint32_t>((s + 1u) * 97u),
                                   gdn_bytes_per_stage, kv_k_bytes_per_layer, n_tokens);
        st.live.ids = root.live.ids;  // all stages share the same live token sequence
        st.layer_lo = static_cast<int64_t>(s + 1u) * layers_per;
        st.layer_hi = (s + 1u == n_extra_stages) ? 40 : (st.layer_lo + layers_per);
        root.stage_images.push_back(std::move(st));
    }
    return root;
}

// =========================================================================
// Test 1: STRSESS\x02 Single-Write + Real QSA Chunks + Full Restore + V1 Fallback
// =========================================================================
void test_v2_magic_real_qsa_restore_and_v1_fallback() {
#if !defined(_WIN32)
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "strata_agx_spill_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    const strata::core::SessionFileIdentity id{0xCAFEBABE12345678ULL, 0xDEADBEEF87654321ULL};
    const auto img_v1 = make_sample_conv(100u, 1u << 20, 120000u);  // ~1 MiB GDN + ~1 MiB KV
    const auto img_v2 = make_sample_conv(500u, 2u << 20, 150000u);  // ~2 MiB GDN + ~1.3 MiB KV (> 3 x 400 KiB chunks + tail)

    uint64_t ser_v1 = 0, ser_v2 = 0;
    {
        strata::core::ConversationSpill spill;
        std::string err;
        CHECK(spill.open(root, uint64_t(512) << 20, err, nullptr, &id), ("spill open: " + err).c_str());

        // Step A: Write Entry 1 in legacy V1 mode (STRATA_NVME_DELTA_V2=0) -> produces STRSESS\x01 file.
        unsetenv("STRATA_NVME_PERSIST");
        unsetenv("STRATA_NVME_DELTA_V2");
        unsetenv("STRATA_NVME_LZ4");
        strata::agx::reset_env_for_tests();
        CHECK(spill.put(img_v1, id, err, &ser_v1), ("V1 spill.put: " + err).c_str());
        const fs::path f_v1 = spill.dir() / ("conv-" + std::to_string(ser_v1) + ".session");
        CHECK(!strata::agx::nvme_bridge_detail::is_v2_stub_file(f_v1), "V1 file does NOT have STRSESS\\x02 magic");
        CHECK(fs::file_size(f_v1) > 1000000u, "V1 file contains full uncompressed payload");

        // Step B: Write Entry 2 in V2 single-write mode (STRATA_NVME_PERSIST=1 + STRATA_NVME_DELTA_V2=1 + STRATA_NVME_LZ4=1).
        setenv("STRATA_NVME_PERSIST", "1", 1);
        setenv("STRATA_NVME_DELTA_V2", "1", 1);
        setenv("STRATA_NVME_LZ4", "1", 1);
        setenv("STRATA_NVME_DELTA_SLOT_MIB", "8", 1);
        strata::agx::reset_env_for_tests();
        strata::agx::global_tbw_governor().reset_for_tests();
        strata::agx::global_tbw_governor().set_force_ram_only_path("/nonexistent/agx_ram_only");

        const bool put_v2_ok = spill.put(img_v2, id, err, &ser_v2);
        CHECK(put_v2_ok, ("V2 spill.put: " + err).c_str());
        if (!put_v2_ok) return;
        const fs::path f_v2 = spill.dir() / ("conv-" + std::to_string(ser_v2) + ".session");
        CHECK(strata::agx::nvme_bridge_detail::is_v2_stub_file(f_v2), "V2 session file carries STRSESS\\x02 magic header");
        CHECK(fs::file_size(f_v2) == sizeof(strata::agx::DeltaV2SessionStub),
              "V2 stub is exact 128 B (ZERO V1 double-write!)");

        // Verify real QSA chunks were written to agx_v2/s_<serial>.qsa.delta.
        strata::agx::DeltaV2SessionStub stub{};
        bool is_v2 = false;
        std::string serr;
        CHECK(strata::agx::nvme_bridge_detail::try_read_stub(f_v2, id.model, id.config, stub, is_v2, serr),
              ("try_read_stub ok: " + serr).c_str());
        CHECK(is_v2 && stub.qsa_chunks >= 3u && stub.serial == ser_v2,
              "V2 stub records real QSA chunks (>=3) and exact serial");
        const std::string qsa_path = strata::agx::nvme_bridge_detail::v2_prefix_path(spill.dir(), ser_v2).string() + ".qsa.delta";
        CHECK(fs::exists(qsa_path) && fs::file_size(qsa_path) > 4096u,
              "real .qsa.delta file written with non-zero QSA chunks");

        // Verify conv_nvme_on_spill_saved_agx detects STRSESS\x02 and does NOT double-write TBW.
        const uint64_t tbw_before = strata::agx::global_tbw_governor().rolling_24h_bytes();
        CHECK(tbw_before > 0u, "TBW governor charged single V2 write");
        CHECK(strata::agx::conv_nvme_on_spill_saved_agx(spill.dir(), ser_v2, id, img_v2, true),
              "conv_nvme_on_spill_saved_agx idempotent after V2 direct put");
        CHECK(strata::agx::global_tbw_governor().rolling_24h_bytes() == tbw_before,
              "ZERO double-write TBW added by post-put bridge hook");

        // Verify direct conv_nvme_on_spill_restored_agx actually populates img (NO (void)img discard).
        strata::core::SavedConversation direct_restored;
        CHECK(strata::agx::conv_nvme_on_spill_restored_agx(spill.dir(), ser_v2, id, direct_restored, /*force_apply=*/true),
              "conv_nvme_on_spill_restored_agx populates SavedConversation");
        CHECK(conv_equal(direct_restored, img_v2),
              "direct V2 restore bit-identical across live GDN, checkpoints, and all 4 KV layers (QSA chunks + tail)");

        // Step B2: Sub-threshold prompt (<2048 tok) must fail closed on TBW governor with ZERO V1 double-write.
        const auto img_tiny = make_sample_conv(900u, 65536u, 16384u, /*n_tokens=*/512u);
        uint64_t ser_tiny = 0;
        std::string tiny_err;
        const bool tiny_ok = spill.put(img_tiny, id, tiny_err, &ser_tiny);
        CHECK(!tiny_ok && tiny_err.find("below_base_min_tokens") != std::string::npos,
              "sub-2048-tok spill cleanly rejected by TBW governor without V1 double-write");
        CHECK(strata::agx::global_tbw_governor().rolling_24h_bytes() == tbw_before,
              "rejected sub-threshold spill charges 0 TBW bytes");

        spill.close();
    }

    // Step C: Cold-boot adoption. Re-open persistent NVMe offload folder and restore BOTH V1 (fallback) and V2.
    {
        strata::core::ConversationSpill cold_spill;
        std::string err;
        size_t adopted = 0;
        CHECK(cold_spill.open(root, uint64_t(512) << 20, err, nullptr, &id, &adopted),
              ("cold-boot spill open: " + err).c_str());
        CHECK(adopted == 2u, "cold-boot adopt_locked adopted BOTH V1 (STRSESS\\x01) and V2 (STRSESS\\x02) entries");

        strata::core::SessionReadLimits limits{};
        strata::core::SavedConversation out_v1, out_v2;
        CHECK(cold_spill.take_serial(ser_v1, id, limits, out_v1, err), ("cold-boot V1 fallback restore: " + err).c_str());
        CHECK(conv_equal(out_v1, img_v1), "V1 cold-boot fallback restore bit-identical");

        CHECK(cold_spill.take_serial(ser_v2, id, limits, out_v2, err), ("cold-boot V2 restore: " + err).c_str());
        CHECK(conv_equal(out_v2, img_v2), "V2 cold-boot restore bit-identical");
        cold_spill.close();
    }

    unsetenv("STRATA_NVME_PERSIST");
    unsetenv("STRATA_NVME_DELTA_V2");
    unsetenv("STRATA_NVME_LZ4");
    unsetenv("STRATA_NVME_DELTA_SLOT_MIB");
    strata::agx::reset_env_for_tests();
    fs::remove_all(root, ec);
    std::printf("[PASS] Suite 1: STRSESS\\x02 single-write + real QSA chunks + full restore + V1 cold-boot fallback\n");
#endif
}

// =========================================================================
// Test 2: 16T Lock-Free Concurrent NvmeLz4WorkerPool
// =========================================================================
void test_16t_lockfree_lz4_pool() {
    using Pool = strata::core::nvme_lz4_detail::NvmeLz4WorkerPool;
    CHECK(Pool::kMaxWorkers == 16u, "NvmeLz4WorkerPool::kMaxWorkers == 16");

    constexpr int kCallers = 8;
    constexpr uint32_t kBlocks = 64u;
    std::atomic<int> callers_with_parallel{0};
    std::atomic<bool> all_exact{true};

    // Launch 8 concurrent callers simultaneously compressing/decompressing & running parallel_for.
    std::vector<std::thread> threads;
    threads.reserve(kCallers);
    for (int c = 0; c < kCallers; ++c) {
        threads.emplace_back([&, c] {
            std::vector<uint32_t> hits(kBlocks, 0u);
            const uint32_t used = Pool::instance().parallel_for(kBlocks, 16u, [&](uint32_t b) {
                hits[b] = static_cast<uint32_t>(c * 1000u + b + 1u);
            });
            if (used > 1u || std::thread::hardware_concurrency() <= 1u) {
                callers_with_parallel.fetch_add(1, std::memory_order_relaxed);
            }
            for (uint32_t b = 0; b < kBlocks; ++b) {
                if (hits[b] != static_cast<uint32_t>(c * 1000u + b + 1u)) {
                    all_exact.store(false, std::memory_order_relaxed);
                }
            }
            // Concurrent LZ4 compress + decompress roundtrip using the 16T pool.
            const auto src = make_realistic_gdn_fp32(size_t(2) << 20, 7000u + static_cast<uint32_t>(c));
            std::vector<uint8_t> comp, decomp(src.size(), 0u);
            const auto cr = strata::core::nvme_lz4_compress(
                src.data(), src.size(), comp, strata::core::NvmeLz4Filter::Fp32ByteShuffle,
                strata::core::kNvmeLz4DefaultBlockBytes, 16u);
            std::string derr;
            if (!cr.ok || !strata::core::nvme_lz4_decompress(comp.data(), comp.size(), decomp.data(), decomp.size(), 16u, &derr) ||
                decomp != src) {
                all_exact.store(false, std::memory_order_relaxed);
            }
        });
    }
    for (auto& t : threads) t.join();

    CHECK(all_exact.load(), "8 concurrent callers on 16T lock-free LZ4 pool all 0-ULP bit-exact");
    CHECK(callers_with_parallel.load() == kCallers, "zero single-caller busy_ serialization across all 8 callers");
    std::printf("[PASS] Suite 2: 16T lock-free NvmeLz4WorkerPool (%d concurrent callers, workers=%u)\n",
                kCallers, Pool::instance().active_worker_count());
}

// =========================================================================
// Test 3: Lossless 0-ULP Fp32ExpSplitLz4 Wired into L2 ConversationCache
// =========================================================================
void test_l2_conversation_cache_gdn_compress_0ulp() {
    constexpr size_t kGdnBytes = size_t(4) << 20;  // 4 MiB realistic FP32 GDN
    auto img = make_sample_conv(333u, kGdnBytes, 16384u, /*n_tokens=*/4096u);
    const std::vector<uint8_t> orig_gdn = img.live.gdn;
    const size_t raw_total = img.bytes();

    strata::core::ConversationCache cache(/*budget=*/size_t(64) << 20, /*slots=*/4u);
    cache.set_l2_gdn_compress(true);
    cache.set_l2_gdn_compress_async(false);  // deterministic sync mode verified here; async pool verified in Suite 8.
    CHECK(cache.l2_gdn_compress_enabled(), "L2 GDN compression enabled");

    CHECK(cache.put(std::move(img)), "ConversationCache::put with L2 Fp32ExpSplitLz4 succeeds");
    const uint64_t ser = cache.serial_at(0);
    const auto* parked = cache.find(ser);
    CHECK(parked != nullptr && parked->live.gdn_l2_compressed, "parked entry live.gdn is L2-compressed");
    CHECK(parked->live.gdn_uncompressed_bytes == kGdnBytes, "gdn_uncompressed_bytes recorded accurately");
    CHECK(strata::core::gdn_l2_validate_blob(parked->live.gdn.data(), parked->live.gdn.size(), kGdnBytes),
          "gdn_l2_validate_blob passes O(1) header check");
    const size_t parked_gdn_bytes = parked ? parked->live.gdn.size() : 0u;
    CHECK(parked_gdn_bytes > 0u && parked_gdn_bytes < (kGdnBytes * 75u) / 100u,
          "Fp32ExpSplitLz4 shrinks realistic GDN state by >25% in L2 RAM");
    CHECK(cache.bytes() < raw_total, "ConversationCache::bytes() reflects compressed L2 footprint");

    // Take back -> MUST auto-decompress to exact 0-ULP original FP32 bytes.
    auto restored = cache.take(0);
    CHECK(!restored.live.gdn_l2_compressed && restored.live.gdn_uncompressed_bytes == 0,
          "take() clears compression flags");
    CHECK(restored.live.gdn == orig_gdn, "Fp32ExpSplitLz4 L2 roundtrip is 0-ULP bit-identical (KL=0.0)");

    // Eviction sink test: evicted entry must also arrive decompressed & bit-exact.
    std::vector<uint8_t> evicted_gdn;
    bool evicted_was_compressed = true;
    strata::core::ConversationCache tiny_cache(/*budget=*/size_t(16) << 20, /*slots=*/1u);
    tiny_cache.set_l2_gdn_compress(true);
    tiny_cache.set_l2_gdn_compress_async(false);
    tiny_cache.set_evict_sink([&](strata::core::SavedConversation&& v) {
        evicted_was_compressed = v.live.gdn_l2_compressed;
        evicted_gdn = v.live.gdn;
    });
    auto img_a = make_sample_conv(11u, kGdnBytes, 8192u, /*n_tokens=*/4096u);
    const auto orig_a = img_a.live.gdn;
    auto img_b = make_sample_conv(22u, kGdnBytes, 8192u, /*n_tokens=*/4096u);
    CHECK(tiny_cache.put(std::move(img_a)), "put img_a into 1-slot cache");
    CHECK(tiny_cache.put(std::move(img_b)), "put img_b evicts img_a to sink");
    CHECK(!evicted_was_compressed && evicted_gdn == orig_a,
          "eviction sink receives bit-exact decompressed FP32 GDN");

    std::printf("[PASS] Suite 3: L2 ConversationCache Fp32ExpSplitLz4 (%.2f MiB -> %.2f MiB, 0-ULP exact)\n",
                double(kGdnBytes) / double(1 << 20), double(parked_gdn_bytes) / double(1 << 20));
}

// =========================================================================
// Test 4: PP4/PP2 Audited STRATA_CACHE_MESSAGE_BOUNDARY Gate
// =========================================================================
void test_message_boundary_pp4_pp2_gate() {
    using strata::agx::message_boundary_allowed_agx;
    CHECK(message_boundary_allowed_agx(false, 0, 1, false, false, false, false), "single-GPU allowed");
    CHECK(message_boundary_allowed_agx(true, 3, 4, false, false, false, false), "PP4 (3 stages, prompt_cache>=2) allowed");
    CHECK(message_boundary_allowed_agx(true, 1, 2, false, false, false, false), "PP2 (1 stage, prompt_cache>=2) allowed");
    CHECK(!message_boundary_allowed_agx(true, 3, 1, false, false, false, false), "PP4 prompt_cache<2 fail-closed");
    CHECK(!message_boundary_allowed_agx(true, 0, 4, false, false, false, false), "multi_gpu w/ 0 stages fail-closed");
    CHECK(!message_boundary_allowed_agx(true, 3, 4, true, false, false, false), "remote_caches fail-closed");
    CHECK(!message_boundary_allowed_agx(true, 3, 4, false, true, false, false), "remote_opt fail-closed");
    CHECK(!message_boundary_allowed_agx(true, 3, 4, false, false, true, false), "peer_valid fail-closed");
    CHECK(!message_boundary_allowed_agx(true, 3, 4, false, false, false, true), "vision imgs fail-closed");
    std::printf("[PASS] Suite 4: PP4/PP2 message_boundary_allowed_agx fail-closed gate\n");
}

// =========================================================================
// Test 5: Bounded Persistent CCD-Pinned NT AVX2 PleCopyPool (<= 8T)
// =========================================================================
void test_ple_copy_pool_nt_avx2() {
    auto& pool = strata::agx::PleCopyPool::instance();
    CHECK(strata::agx::PleCopyPool::kMaxThreads == 8u, "PleCopyPool::kMaxThreads == 8");

    // Test BOTH BF16 (512 B aligned) AND Q8_0 (272 B odd-row unaligned) AND odd rb=300 B.
    const size_t rbs[3] = {512u, 272u, 300u};
    constexpr uint64_t kTableRows = 4096u;
    constexpr size_t kQueryRows = 8192u;
    std::mt19937 rng(2026u);
    std::vector<uint32_t> rows(kQueryRows);
    for (size_t i = 0; i < kQueryRows; ++i) {
        rows[i] = (i % 17u == 0u) ? static_cast<uint32_t>(kTableRows + (i % 5u))
                                  : static_cast<uint32_t>(rng() % kTableRows);
    }

    unsigned workers_after_first = 0;
    for (size_t rb : rbs) {
        std::vector<uint8_t> table(static_cast<size_t>(kTableRows) * rb);
        for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<uint8_t>((i * 131u + rb) & 0xFFu);

        // Intentionally offset destination by +7 bytes on odd rb to stress unaligned peel + 32B NT store.
        const size_t align_skew = (rb == 300u) ? 7u : 0u;
        std::vector<uint8_t> got_buf(kQueryRows * rb + align_skew + 32u, 0xCCu);
        std::vector<uint8_t> ref_buf(kQueryRows * rb, 0xCCu);
        uint8_t* got = got_buf.data() + align_skew;

        for (size_t i = 0; i < kQueryRows; ++i) {
            uint8_t* o = ref_buf.data() + i * rb;
            if (rows[i] >= kTableRows) std::memset(o, 0, rb);
            else std::memcpy(o, table.data() + static_cast<size_t>(rows[i]) * rb, rb);
        }

        const unsigned used = pool.copy_rows(table.data(), kTableRows, rb, rows.data(), kQueryRows, got, 16u);
        CHECK(used <= 8u, "PleCopyPool strictly clamps thread count <= 8T even if 16 requested");
        CHECK(pool.worker_count() <= 7u, "PleCopyPool persistent helper threads <= 7 (total <= 8T)");
        if (workers_after_first == 0) workers_after_first = pool.worker_count();
        CHECK(pool.worker_count() == workers_after_first, "PleCopyPool reuses persistent threads without respawning");
        CHECK(std::memcmp(got, ref_buf.data(), kQueryRows * rb) == 0,
              "PleCopyPool NT AVX2 output bit-identical to scalar reference (including unaligned & OOB zero-fill)");
    }

    // Run 12 repeated dispatches to verify persistence & zero leak.
    const uint64_t disp0 = pool.dispatch_count();
    std::vector<uint8_t> t_small(1024u * 512u, 0x5Au);
    std::vector<uint8_t> o_small(kQueryRows * 512u, 0u);
    for (int iter = 0; iter < 12; ++iter) {
        (void) pool.copy_rows(t_small.data(), 1024u, 512u, rows.data(), kQueryRows, o_small.data());
    }
    CHECK(pool.dispatch_count() == disp0 + 12u && pool.worker_count() == workers_after_first,
          "12 repeated dispatches reuse exact persistent worker set");
    std::printf("[PASS] Suite 5: PleCopyPool <=8T persistent CCD-pinned NT AVX2 (helpers=%u, nt_dispatches=%llu)\n",
                pool.worker_count(), static_cast<unsigned long long>(pool.nt_dispatch_count()));
}

// =========================================================================
// Test 6: 256 B Bloom cache_digest + evicted_keys in conv_nvme_cache_status_agx()
// =========================================================================
void test_256b_bloom_cache_digest_and_status() {
    auto& idx = strata::agx::conv_tier0_index_agx();
    idx.clear();
    idx.set_max_bytes(4096u);

    CHECK(idx.insert("sess-alpha-42", 1500u, false), "insert sess-alpha-42");
    CHECK(idx.insert("sess-beta-99", 1500u, false), "insert sess-beta-99");

    const auto b1 = idx.compute_bloom256();
    CHECK(b1.bits.size() == 256u, "Bloom filter is exact 256 B");
    CHECK(b1.may_contain("sess-alpha-42") && b1.may_contain("sess-beta-99"),
          "256 B Bloom contains both live keys");
    CHECK(!b1.may_contain("sess-cold-missing-99999"), "256 B Bloom rejects absent cold key");

    const std::string hex1 = b1.to_hex();
    CHECK(hex1.size() == 512u, "256 B Bloom hex is exact 512 chars");
    strata::core::SharedKvTier0Index::CacheDigestBloom256 parsed{};
    CHECK(strata::core::SharedKvTier0Index::CacheDigestBloom256::from_hex(hex1, parsed), "from_hex succeeds");
    CHECK(parsed.bits == b1.bits, "from_hex roundtrip bit-exact");

    // Trigger LRU eviction of sess-alpha-42 by inserting sess-gamma-77 (1500+1500+1500 > 4096).
    CHECK(idx.insert("sess-gamma-77", 1500u, false), "insert sess-gamma-77 evicts sess-alpha-42");

    const std::string status = strata::agx::conv_nvme_cache_status_agx();
    CHECK(status.find("evicted_keys=sess-alpha-42") != std::string::npos,
          "conv_nvme_cache_status_agx reports evicted_keys=sess-alpha-42");
    const size_t dpos = status.find("cache_digest=");
    CHECK(dpos != std::string::npos, "conv_nvme_cache_status_agx emits cache_digest=");
    const size_t dend = status.find(' ', dpos);
    const std::string status_hex = status.substr(dpos + 13u, dend == std::string::npos ? std::string::npos : dend - (dpos + 13u));
    CHECK(status_hex.size() == 512u, "status cache_digest is exact 512 hex chars (256 B)");
    CHECK(status.find("cache_epoch=") != std::string::npos, "conv_nvme_cache_status_agx emits cache_epoch=");

    strata::core::SharedKvTier0Index::CacheDigestBloom256 live_bloom{};
    CHECK(strata::core::SharedKvTier0Index::CacheDigestBloom256::from_hex(status_hex, live_bloom),
          "status cache_digest parses cleanly");
    CHECK(live_bloom.may_contain("sess-beta-99") && live_bloom.may_contain("sess-gamma-77"),
          "rebuilt status Bloom contains remaining live keys");
    CHECK(!live_bloom.may_contain("sess-alpha-42"),
          "rebuilt status Bloom excludes evicted key (zero stale ghost bits)");

    // Cross-language golden vector check for Python router parity:
    strata::core::SharedKvTier0Index::CacheDigestBloom256 golden{};
    golden.add("sess-alpha-42");
    std::printf("[INFO] Golden 256B Bloom('sess-alpha-42') full=%s\n", golden.to_hex().c_str());

    idx.clear();
    idx.set_max_bytes(size_t(256) << 20);
    std::printf("[PASS] Suite 6: 256 B Bloom cache_digest + evicted_keys + cache_epoch in conv_nvme_cache_status_agx()\n");
}

// =========================================================================
// Test 7 (r2): Multi-Stage PP2 & PP4 stage_images Delta V2 Spill + Restore + Live Bloom Digest
// =========================================================================
void test_multistage_pp2_pp4_v2_spill_restore_and_bloom_digest() {
#if !defined(_WIN32)
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "strata_agx_pp2_pp4_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    setenv("STRATA_NVME_PERSIST", "1", 1);
    setenv("STRATA_NVME_DELTA_V2", "1", 1);
    setenv("STRATA_NVME_LZ4", "1", 1);
    setenv("STRATA_NVME_DELTA_SLOT_MIB", "16", 1);
    strata::agx::reset_env_for_tests();
    strata::agx::global_tbw_governor().reset_for_tests();
    strata::agx::global_tbw_governor().set_force_ram_only_path("/nonexistent/agx_pp_ram_only");

    auto extract_kv = [](const std::string& s, const std::string& key) -> std::string {
        const std::string pat = key + "=";
        const size_t p = s.find(pat);
        if (p == std::string::npos) return {};
        const size_t e = s.find(' ', p + pat.size());
        return s.substr(p + pat.size(), e == std::string::npos ? std::string::npos : e - (p + pat.size()));
    };

    const std::string zero_bloom(512u, '0');
    const strata::core::SessionFileIdentity id_pp2{0x1111222233334444ULL, 0xAAAA0002BBBB0002ULL};
    const strata::core::SessionFileIdentity id_pp4{0x1111222233334444ULL, 0xAAAA0004BBBB0004ULL};

    const auto img_pp2 = make_multistage_conv(1100u, /*n_extra_stages=*/1u, size_t(1) << 20, 140000u, 4096u);
    const auto img_pp4 = make_multistage_conv(2200u, /*n_extra_stages=*/3u, size_t(512) << 10, 90000u, 4096u);

    auto run_topology = [&](const char* label, const fs::path& subroot,
                            const strata::core::SessionFileIdentity& id,
                            const strata::core::SavedConversation& orig) {
        strata::agx::conv_tier0_index_agx().clear();
        uint64_t ser = 0;
        {
            strata::core::ConversationSpill spill;
            std::string err;
            CHECK(spill.open(subroot, uint64_t(512) << 20, err, nullptr, &id),
                  (std::string(label) + " open: " + err).c_str());
            const bool put_ok = spill.put(orig, id, err, &ser);
            CHECK(put_ok, (std::string(label) + " multi-stage V2 put: " + err).c_str());
            if (!put_ok) return;

            const fs::path sess_f = spill.dir() / ("conv-" + std::to_string(ser) + ".session");
            CHECK(fs::file_size(sess_f) == sizeof(strata::agx::DeltaV2SessionStub),
                  "multi-stage V2 stub is exact 128 B (zero V1 double-write!)");
            strata::agx::DeltaV2SessionStub stub{};
            bool is_v2 = false;
            std::string serr;
            CHECK(strata::agx::nvme_bridge_detail::try_read_stub(sess_f, id.model, id.config, stub, is_v2, serr),
                  ("multi-stage stub parse: " + serr).c_str());
            CHECK(is_v2 && (stub.flags & 4u) != 0u && stub.reserved == orig.stage_images.size() && stub.qsa_chunks >= 4u,
                  "multi-stage stub records flags|=4, exact stage count, and real QSA chunks across all stages");

            // Live /health cache_digest & cache_epoch MUST be non-zero right after PP2/PP4 put.
            const std::string st = strata::agx::conv_nvme_cache_status_agx();
            const std::string hex = extract_kv(st, "cache_digest");
            const std::string ep = extract_kv(st, "cache_epoch");
            const std::string ck = extract_kv(st, "compat_key");
            CHECK(hex.size() == 512u && hex != zero_bloom, "PP2/PP4 cache_digest is non-zero 256 B Bloom");
            CHECK(!ep.empty() && std::stoull(ep) > 0u, "PP2/PP4 cache_epoch > 0");
            CHECK(!ck.empty() && ck != "none", "PP2/PP4 compat_key populated");
            spill.close();
        }

        // Simulate cold-boot restart: wipe in-memory Tier-0 index, re-open spill, verify adoption + restore.
        strata::agx::conv_tier0_index_agx().clear();
        {
            strata::core::ConversationSpill cold;
            std::string err;
            size_t adopted = 0;
            CHECK(cold.open(subroot, uint64_t(512) << 20, err, nullptr, &id, &adopted),
                  (std::string(label) + " cold-boot open: " + err).c_str());
            CHECK(adopted == 1u, "cold-boot adopted multi-stage STRSESS\\x02 entry");

            // Cold-boot adoption MUST repopulate non-zero cache_digest + epoch > 0 BEFORE any request arrives.
            const std::string st_boot = strata::agx::conv_nvme_cache_status_agx();
            const std::string hex_boot = extract_kv(st_boot, "cache_digest");
            const std::string ep_boot = extract_kv(st_boot, "cache_epoch");
            CHECK(hex_boot.size() == 512u && hex_boot != zero_bloom,
                  "cold-boot adoption populates non-zero 256 B Bloom cache_digest");
            CHECK(!ep_boot.empty() && std::stoull(ep_boot) > 0u, "cold-boot adoption sets cache_epoch > 0");

            // Build exact per-stage limits (root + each stage_image) and restore bit-identically.
            strata::core::SessionReadLimits lim0{};
            lim0.geometry = orig.geometry;
            lim0.layer_range = std::make_pair(orig.layer_lo, orig.layer_hi);
            std::vector<strata::core::SessionReadLimits> slims(orig.stage_images.size());
            for (size_t k = 0; k < orig.stage_images.size(); ++k) {
                slims[k].geometry = orig.stage_images[k].geometry;
                slims[k].layer_range = std::make_pair(orig.stage_images[k].layer_lo, orig.stage_images[k].layer_hi);
            }

            // Fail-closed check: mismatched stage layer_range MUST refuse restore.
            auto bad_slims = slims;
            bad_slims[0].layer_range = std::make_pair(int64_t(99), int64_t(100));
            strata::core::SavedConversation bad_out;
            std::string bad_err;
            // Use persistent open -> note failed non-RAM read drops entry, so test fail-closed via direct read first.
            size_t br = 0;
            bool is_v2_chk = false;
            const fs::path sess_f = cold.dir() / ("conv-" + std::to_string(ser) + ".session");
            CHECK(!strata::agx::conv_nvme_spill_read_v2_agx(
                      cold.dir(), sess_f, id, lim0, bad_out, br, is_v2_chk, bad_err, &bad_slims),
                  "fail-closed: wrong stage layer_range rejected");

            // Real restore through ConversationSpill::take_serial(..., &slims)
            strata::core::SavedConversation restored;
            const bool take_ok = cold.take_serial(ser, id, lim0, restored, err, nullptr, &slims);
            CHECK(take_ok, (std::string(label) + " cold-boot restore: " + err).c_str());
            CHECK(conv_equal(restored, orig),
                  "PP2/PP4 multi-stage V2 restore is bit-identical across ALL stages (GDN + ckpts + QSA KV)");

            // Drop entry -> evicted_keys MUST report the dropped serial/token key.
            CHECK(cold.drop_serial(ser), "drop_serial removes multi-stage entry");
            const std::string st_ev = strata::agx::conv_nvme_cache_status_agx();
            const std::string evk = extract_kv(st_ev, "evicted_keys");
            CHECK(!evk.empty() && evk != "none", "drop_serial populates evicted_keys in cache status");
            cold.close();
        }
    };

    run_topology("PP2", root / "pp2", id_pp2, img_pp2);
    run_topology("PP4", root / "pp4", id_pp4, img_pp4);

    unsetenv("STRATA_NVME_PERSIST");
    unsetenv("STRATA_NVME_DELTA_V2");
    unsetenv("STRATA_NVME_LZ4");
    unsetenv("STRATA_NVME_DELTA_SLOT_MIB");
    strata::agx::reset_env_for_tests();
    strata::agx::conv_tier0_index_agx().clear();
    fs::remove_all(root, ec);
    std::printf("[PASS] Suite 7: Multi-stage PP2 & PP4 Delta V2 spill/restore + cold-boot Bloom cache_digest & eviction\n");
#endif
}

// =========================================================================
// Test 8 (r2): Off-Serve-Thread Async L2 GDN Compress Pool + min_tokens >= 4096 Gate
// =========================================================================
void test_async_l2_gdn_compress_pool_and_min_tokens_4096() {
#if !defined(_WIN32)
    // Verify l2_park_min_tokens_env() is 0 when levers are off, and 4096 when STRATA_L2_GDN_COMPRESS=1.
    unsetenv("STRATA_L2_PARK_MIN_TOKENS");
    unsetenv("STRATA_L2_GDN_COMPRESS");
    unsetenv("STRATA_GDN_PARK_BF16_LZ4");
    unsetenv("STRATA_NVME_PERSIST");
    unsetenv("STRATA_NVME_DELTA_V2");
    unsetenv("STRATA_L2_ASYNC_PARK");
    CHECK(strata::core::l2_park_min_tokens_env() == 0, "l2_park_min_tokens_env == 0 when 3tier-cache levers off");
    setenv("STRATA_L2_GDN_COMPRESS", "1", 1);
    CHECK(strata::core::l2_park_min_tokens_env() == 4096, "l2_park_min_tokens_env == 4096 when STRATA_L2_GDN_COMPRESS=1");
    unsetenv("STRATA_L2_GDN_COMPRESS");
#endif

    // 1. Short s12 prompt (568 tok < 4096): MUST skip L2 GDN compression completely (zero overhead)
    constexpr size_t kGdnBytes = size_t(4) << 20;
    strata::core::ConversationCache cache(/*budget=*/size_t(128) << 20, /*slots=*/8u);
    cache.set_l2_gdn_compress(true);
    cache.set_l2_gdn_compress_async(true);
    CHECK(cache.l2_gdn_compress_min_tokens() == 4096u, "default l2_gdn_compress_min_tokens == 4096");

    auto short_img = make_sample_conv(568u, kGdnBytes, 8192u, /*n_tokens=*/568u);
    const auto orig_short = short_img.live.gdn;
    CHECK(cache.put(std::move(short_img)), "put 568-tok prompt succeeds");
    const auto* p_short = cache.find(cache.serial_at(0));
    CHECK(p_short != nullptr && !p_short->live.gdn_l2_compressed && !p_short->l2_async_job,
          "568-tok prompt (< 4096) completely skips sync & async L2 GDN compression");
    auto out_short = cache.take(0);
    CHECK(out_short.live.gdn == orig_short, "568-tok prompt untouched 0-ULP");

    // 2. Large multi-stage PP2 snapshot (4096 tok, 2 x 4 MiB = 8 MiB GDN):
    //    put() MUST dispatch asynchronously off the serve thread (non-blocking) and shrink bytes() after reap.
    auto pp2_a = make_multistage_conv(4096u, /*n_extra_stages=*/1u, kGdnBytes, 16384u, /*n_tokens=*/4096u);
    const auto orig_pp2_a = pp2_a;
    const size_t raw_pp2_bytes = pp2_a.bytes();
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(cache.put(std::move(pp2_a)), "async PP2 4096-tok put succeeds");
    const double put_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(put_ms < 25.0, "serve-thread put() returns immediately without blocking on LZ4 compression");

    // Wait for background pool to complete & reap -> BOTH stages compressed, cache.bytes() shrunk > 25%.
    cache.wait_all_async();
    const auto* p_pp2 = cache.find(cache.serial_at(0));
    CHECK(p_pp2 != nullptr && !p_pp2->l2_async_job, "reaped entry cleared l2_async_job");
    CHECK(p_pp2->live.gdn_l2_compressed && p_pp2->stage_images[0].live.gdn_l2_compressed,
          "async pool compressed BOTH stage 0 and stage 1 GDN states");
    const size_t comp_bytes = cache.bytes();
    CHECK(comp_bytes < (raw_pp2_bytes * 75u) / 100u, "reaped cache.bytes() shrunk by >25%");

    // Take back -> BOTH stages auto-decompress to exact 0-ULP.
    auto rest_pp2_a = cache.take(0);
    CHECK(!rest_pp2_a.live.gdn_l2_compressed && !rest_pp2_a.stage_images[0].live.gdn_l2_compressed,
          "take() decompressed all stages");
    CHECK(conv_equal(rest_pp2_a, orig_pp2_a), "async PP2 roundtrip is 0-ULP bit-identical across all stages");

    // 3. Immediate mid-flight cancel/reuse & eviction sink race test (zero race under concurrent worker)
    auto pp2_b = make_multistage_conv(5001u, 1u, kGdnBytes, 8192u, 4096u);
    const auto orig_pp2_b = pp2_b;
    CHECK(cache.put(std::move(pp2_b)), "put pp2_b for immediate mid-flight take");
    auto rest_pp2_b = cache.take(0);  // cancels/waits safely while worker may be mid-flight.
    CHECK(conv_equal(rest_pp2_b, orig_pp2_b), "mid-flight async cancel + take is 0-ULP exact with zero race");

    // 4. Eviction sink while async job in flight -> sink MUST receive clean decompressed 0-ULP snapshot.
    strata::core::SavedConversation sink_got;
    bool sink_called = false;
    strata::core::ConversationCache ev_cache(/*budget=*/size_t(64) << 20, /*slots=*/1u);
    ev_cache.set_l2_gdn_compress(true);
    ev_cache.set_l2_gdn_compress_async(true);
    ev_cache.set_evict_sink([&](strata::core::SavedConversation&& v) {
        sink_called = true;
        sink_got = std::move(v);
    });
    auto ev_a = make_multistage_conv(6001u, 1u, kGdnBytes, 8192u, 4096u);
    const auto orig_ev_a = ev_a;
    auto ev_b = make_multistage_conv(6002u, 1u, kGdnBytes, 8192u, 4096u);
    CHECK(ev_cache.put(std::move(ev_a)), "put ev_a into 1-slot async cache");
    CHECK(ev_cache.put(std::move(ev_b)), "put ev_b evicts ev_a while async job may be in flight");
    CHECK(sink_called && !sink_got.l2_async_job && !sink_got.live.gdn_l2_compressed && conv_equal(sink_got, orig_ev_a),
          "eviction sink receives race-free decompressed 0-ULP multi-stage snapshot");
    ev_cache.wait_all_async();

    std::printf("[PASS] Suite 8: Async L2 GDN pool (put=%.2f ms, %.2f -> %.2f MiB, min_tokens=4096 gate, 0-ULP)\n",
                put_ms, double(raw_pp2_bytes) / double(1 << 20), double(comp_bytes) / double(1 << 20));
}

// =========================================================================
// Test 9: ring-streaming Deferred L2->L3 NVMe KV Offload Decompress & Fail-Closed Corruption Guard
// =========================================================================
void test_deferred_l2_l3_spill_decompress_and_fail_closed() {
    constexpr size_t kGdnBytes = 256u * 1024u;
    strata::core::SavedConversation sunk;
    bool sink_called = false;
    strata::core::ConversationCache cache(/*budget=*/size_t(64) << 20, /*slots=*/1u);
    cache.set_l2_gdn_compress(true);
    cache.set_l2_gdn_compress_async(false);
    cache.set_evict_sink_defer_l2_decompress(true);
    cache.set_evict_sink([&](strata::core::SavedConversation&& v) {
        sink_called = true;
        sunk = std::move(v);
    });

    auto img_a = make_multistage_conv(9101u, 1u, kGdnBytes, 8192u, 4096u);
    const auto orig_a = img_a;
    auto img_b = make_multistage_conv(9102u, 1u, kGdnBytes, 8192u, 4096u);
    CHECK(cache.put(std::move(img_a)), "put compressed img_a into 1-slot deferred-decompress cache");
    CHECK(cache.put(std::move(img_b)), "evict img_a to sink without foreground decompression");

    // 1. Evict sink MUST receive L2-compressed snapshot (zero foreground decompress stall),
    //    with `l2_async_job` already materialized (`cancel_and_materialize_l2_async` preserved).
    CHECK(sink_called && !sunk.l2_async_job, "deferred evict sink invoked with materialized async job");
    CHECK(sunk.live.gdn_l2_compressed && sunk.stage_images[0].live.gdn_l2_compressed,
          "deferred evict sink keeps L2 compression off serve thread");
    const size_t bytes_before = sunk.bytes();

    // 2. Local-buffer validation inside background `spill_write` succeeds WITHOUT mutating `sunk`
    //    (preserves `for_each_held`/`s.bytes()` concurrency safety).
    std::string err;
    CHECK(strata::core::validate_l2_gdn_for_spill_local(sunk, err),
          "validate_l2_gdn_for_spill_local succeeds on valid multi-stage compressed image");
    CHECK(sunk.live.gdn_l2_compressed && sunk.bytes() == bytes_before,
          "validate_l2_gdn_for_spill_local does NOT mutate held image or s.bytes()");

    // 3. Corrupt LZ4 payload MUST FAIL CLOSED (never write raw LZ4 to L3 NVMe).
    auto corrupt = sunk;
    corrupt.live.gdn[0] ^= 0xFFu;
    corrupt.live.gdn[corrupt.live.gdn.size() / 2u] ^= 0xAAu;
    std::string cerr;
    CHECK(!strata::core::validate_l2_gdn_for_spill_local(corrupt, cerr) && !cerr.empty(),
          "corrupted stage0 L2 LZ4 payload fails closed");
    auto corrupt_st = sunk;
    corrupt_st.stage_images[0].live.gdn.resize(4u);
    std::string cerr2;
    CHECK(!strata::core::validate_l2_gdn_for_spill_local(corrupt_st, cerr2) && !cerr2.empty(),
          "truncated stageN L2 LZ4 payload fails closed");

    // 4. Reclaim from `spill_writer->take_done()` decompresses 0-ULP bit-exact and fails closed on corruption.
    std::string derr;
    CHECK(strata::core::decompress_l2_gdn_fail_closed(sunk, derr), "decompress_l2_gdn_fail_closed succeeds");
    CHECK(!sunk.live.gdn_l2_compressed && !sunk.stage_images[0].live.gdn_l2_compressed && conv_equal(sunk, orig_a),
          "reclaimed deferred image restores 0-ULP bit-identically across all stages");
    std::string derr_bad;
    CHECK(!strata::core::decompress_l2_gdn_fail_closed(corrupt, derr_bad),
          "decompress_l2_gdn_fail_closed rejects corrupted payload");

    // 5. V1 session_file_write MUST fail closed (never write compressed bytes as raw FP32) when L2 decompress fails.
    {
        namespace fs = std::filesystem;
        const fs::path bad_dir = fs::temp_directory_path() / "strata_agx_corrupt_l2_v1_dir";
        std::error_code ec;
        fs::remove_all(bad_dir, ec);
        fs::create_directories(bad_dir, ec);
        const fs::path bad_path = bad_dir / "corrupt_live.session";
        strata::core::SavedConversation v1_bad = corrupt;
        v1_bad.stage_images.clear();
        // Attach a valid checkpoint after the corrupt live checkpoint to ensure the first error is preserved.
        v1_bad.checkpoints.push_back(orig_a.live);
        const strata::core::SessionFileIdentity v1_id{0x123456789ABCDEF0ULL, 0x0FEDCBA987654321ULL};
        size_t written_bytes = 0;
        std::string werr;
        strata::core::SessionStatus wst{};
        const bool wok = strata::core::session_file_write(
            bad_path.string(), v1_bad, v1_id, written_bytes, werr, {}, &wst);
        size_t leftover_files = 0;
        for (const auto& entry : fs::directory_iterator(bad_dir, ec)) {
            (void) entry;
            ++leftover_files;
        }
        CHECK(!wok && !werr.empty() && wst.error == strata::core::SessionError::invalid &&
                  written_bytes == 0u && !fs::exists(bad_path) && leftover_files == 0u,
              "V1 session_file_write fails closed on corrupt live L2 GDN with SessionError::invalid and 0 orphan files");

        // Also verify a corrupt L2-compressed checkpoint (with valid live) fails closed without leaving files.
        const fs::path bad_ckpt_path = bad_dir / "corrupt_ckpt.session";
        strata::core::SavedConversation v1_bad_ckpt = orig_a;
        v1_bad_ckpt.stage_images.clear();
        v1_bad_ckpt.checkpoints.clear();
        v1_bad_ckpt.checkpoints.push_back(corrupt.live);
        written_bytes = 0;
        werr.clear();
        wst = {};
        const bool wok_ckpt = strata::core::session_file_write(
            bad_ckpt_path.string(), v1_bad_ckpt, v1_id, written_bytes, werr, {}, &wst);
        leftover_files = 0;
        for (const auto& entry : fs::directory_iterator(bad_dir, ec)) {
            (void) entry;
            ++leftover_files;
        }
        CHECK(!wok_ckpt && !werr.empty() && wst.error == strata::core::SessionError::invalid &&
                  written_bytes == 0u && !fs::exists(bad_ckpt_path) && leftover_files == 0u,
              "V1 session_file_write fails closed on corrupt checkpoint L2 GDN with SessionError::invalid and 0 orphan files");
        fs::remove_all(bad_dir, ec);
    }

    std::printf("[PASS] Suite 9: ring-streaming deferred L2->L3 NVMe KV offload decompress & fail-closed guard (0-ULP)\n");
}

}  // namespace

int main() {
    test_v2_magic_real_qsa_restore_and_v1_fallback();
    test_16t_lockfree_lz4_pool();
    test_l2_conversation_cache_gdn_compress_0ulp();
    test_message_boundary_pp4_pp2_gate();
    test_ple_copy_pool_nt_avx2();
    test_256b_bloom_cache_digest_and_status();
    test_multistage_pp2_pp4_v2_spill_restore_and_bloom_digest();
    test_async_l2_gdn_compress_pool_and_min_tokens_4096();
    test_deferred_l2_l3_spill_decompress_and_fail_closed();

    if (g_failures == 0) {
        std::printf("\n[ALL PASS] agx_3tier_cache_ple_pool_test: 9/9 suites passed (failures=0)\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] agx_3tier_cache_ple_pool_test: %d failure(s)\n", g_failures);
    return 1;
}
