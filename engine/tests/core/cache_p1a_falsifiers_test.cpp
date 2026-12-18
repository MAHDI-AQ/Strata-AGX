// Phase 1A Caching Unit & Adversarial Falsifier Suite (F2 + F5 + FlatRing + TBW + #9486/#9703/#9744/#9000)
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/core/gdn_compress.hpp"
#include "strata/core/nvme_delta_v2.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;

namespace {

int g_checks = 0;
void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [%d]: %s\n", g_checks, msg);
        std::exit(1);
    }
}

struct FakeOs final : SegmentPoolOs {
    std::atomic<size_t> releases{0};
    std::atomic<size_t> released_bytes{0};
    void* reserve(size_t bytes) override {
        void* p = nullptr;
        if (::posix_memalign(&p, size_t(2) << 20, bytes) != 0) return nullptr;
        std::memset(p, 0, bytes);
        return p;
    }
    void unreserve(void* base, size_t) override { std::free(base); }
    bool commit(void*, size_t) override { return true; }
    bool populate(void*, size_t) override { return true; }
    void release(void* p, size_t n) override {
        ++releases;
        released_bytes += n;
        std::memset(p, 0xA5, n);
    }
};

// ============================================================================
// F2: 32-Bounce GDN Decay-Stall Torture (Philox SR vs RNE Negative Control +
//     Exact FP32 conv4 + Lossless FP32 Exp-Split LZ4 Auto-Fallback + FP8 Ban)
// ============================================================================
void test_f2_gdn_32_bounce() {
    check(gdn_park_fp8_is_banned(), "F2: Block-FP8 is permanently banned");

    constexpr size_t n_layers = 8;
    constexpr size_t s_per_layer = 2048;
    constexpr size_t conv_per_layer = 256;
    constexpr size_t row_floats = s_per_layer + conv_per_layer;
    constexpr size_t total_floats = n_layers * row_floats;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> ref_fp32(total_floats);
    for (size_t i = 0; i < total_floats; ++i) ref_fp32[i] = dist(rng);

    std::vector<float> sr_state = ref_fp32;
    std::vector<float> rne_state = ref_fp32;

    // 32 back-to-back [small decay update -> compress -> decompress] cycles:
    // Each turn applies a small sub-ULP-of-BF16 update: S <- (1 - alpha) * S + alpha * target
    // with alpha = 0.0012f (< 0.5 * BF16 ULP at |S|~1.0, where 1 BF16 ULP = 2^-7 = 0.0078125!).
    // Deterministic RNE rounds EVERY update back to S (100% decay-stall!), while Philox SR stays unbiased!
    std::vector<float> target_u(total_floats);
    for (size_t i = 0; i < total_floats; ++i) target_u[i] = 2.0f + 0.25f * dist(rng);

    constexpr float alpha = 0.0012f;
    double sr_mean_bias_first = 0.0;
    double sr_mean_bias_last = 0.0;
    double rne_mean_bias_last = 0.0;

    for (uint64_t turn = 1; turn <= 32; ++turn) {
        for (size_t l = 0; l < n_layers; ++l) {
            const size_t base = l * row_floats;
            for (size_t i = 0; i < s_per_layer; ++i) {
                ref_fp32[base + i]  = (1.0f - alpha) * ref_fp32[base + i]  + alpha * target_u[base + i];
                sr_state[base + i]  = (1.0f - alpha) * sr_state[base + i]  + alpha * target_u[base + i];
                rne_state[base + i] = (1.0f - alpha) * rne_state[base + i] + alpha * target_u[base + i];
            }
            // conv4 evolves cleanly too (must stay bit-exact FP32!)
            for (size_t i = s_per_layer; i < row_floats; ++i) {
                const float v = ref_fp32[base + i] * 0.99f + 0.01f * target_u[base + i];
                ref_fp32[base + i] = v;
                sr_state[base + i] = v;
                rne_state[base + i] = v;
            }
        }

        GdnCompressedBlob blob_sr, blob_rne;
        std::string err;
        GdnCompressParams p_sr;
        p_sr.mode = GdnCompressMode::Bf16ExpSplitLz4;
        p_sr.use_stochastic_rounding = true;
        p_sr.session_hash = 0xDEADBEEF12345678ULL;
        p_sr.turn_seq = turn;
        check(gdn_compress_state(sr_state.data(), n_layers, s_per_layer, conv_per_layer, p_sr, blob_sr, err),
              "F2: BF16+Exp-Split LZ4 (SR) compress succeeded");
        std::vector<float> restored_sr;
        GdnCompressMode out_mode{};
        check(gdn_decompress_state(blob_sr.data.data(), blob_sr.data.size(), restored_sr, &out_mode, err),
              "F2: BF16+Exp-Split LZ4 (SR) decompress succeeded");
        check(out_mode == GdnCompressMode::Bf16ExpSplitLz4, "F2: SR mode roundtrip");
        sr_state = std::move(restored_sr);

        // Verify conv4 is 100% BIT-IDENTICAL FP32 across every single bounce!
        for (size_t l = 0; l < n_layers; ++l) {
            const size_t base = l * row_floats + s_per_layer;
            check(std::memcmp(sr_state.data() + base, ref_fp32.data() + base, conv_per_layer * sizeof(float)) == 0,
                  "F2: conv4 stayed bit-identical FP32");
        }

        // Negative control: deterministic RNE
        GdnCompressParams p_rne = p_sr;
        p_rne.use_stochastic_rounding = false;
        check(gdn_compress_state(rne_state.data(), n_layers, s_per_layer, conv_per_layer, p_rne, blob_rne, err),
              "F2: BF16 RNE negative control compress");
        std::vector<float> restored_rne;
        check(gdn_decompress_state(blob_rne.data.data(), blob_rne.data.size(), restored_rne, nullptr, err),
              "F2: BF16 RNE negative control decompress");
        rne_state = std::move(restored_rne);

        // Measure signed mean bias across S (mean(approx - ref)) — captures decay-stall!
        double sum_sr = 0.0, sum_rne = 0.0;
        for (size_t l = 0; l < n_layers; ++l) {
            const size_t base = l * row_floats;
            for (size_t i = 0; i < s_per_layer; ++i) {
                sum_sr += double(sr_state[base + i]) - double(ref_fp32[base + i]);
                sum_rne += double(rne_state[base + i]) - double(ref_fp32[base + i]);
            }
        }
        const double mean_sr = std::abs(sum_sr) / double(n_layers * s_per_layer);
        const double mean_rne = std::abs(sum_rne) / double(n_layers * s_per_layer);
        if (turn == 1) sr_mean_bias_first = mean_sr;
        if (turn == 32) {
            sr_mean_bias_last = mean_sr;
            rne_mean_bias_last = mean_rne;
        }
    }

    const double sr_slope = (sr_mean_bias_last - sr_mean_bias_first) / 31.0;
    std::printf("[F2] 32-bounce GDN: SR |mean_bias|=%.6f (slope=%.6f/turn) vs RNE_neg_ctrl |mean_bias|=%.6f\n",
                sr_mean_bias_last, sr_slope, rne_mean_bias_last);
    check(sr_mean_bias_last < 2.0e-3, "F2: Philox SR mean bias <= 2.0e-3 after 32 bounces");
    check(sr_slope < 1.0e-4, "F2: Philox SR drift slope < 1.0e-4/turn");
    check(rne_mean_bias_last > 5.0 * sr_mean_bias_last && rne_mean_bias_last > 2.0e-3,
          "F2: RNE negative control provably fails 2.0e-3 decay-stall gate (locking Philox SR)");

    // Lossless FP32 Exp-Split + LZ4 auto-fallback check (0-ULP bit-exact!)
    GdnCompressedBlob blob_fp32;
    std::string err;
    GdnCompressParams p_auto;
    p_auto.mode = GdnCompressMode::Bf16ExpSplitLz4;
    check(gdn_compress_with_auto_fallback(ref_fp32.data(), n_layers, s_per_layer, conv_per_layer,
                                          p_auto, /*force_lossless=*/true, blob_fp32, err),
          "F2: Lossless FP32 Exp-Split + LZ4 fallback compress");
    check(blob_fp32.mode == GdnCompressMode::Fp32ExpSplitLz4, "F2: auto-fallback selected Fp32ExpSplitLz4");
    std::vector<float> restored_fp32;
    check(gdn_decompress_state(blob_fp32.data.data(), blob_fp32.data.size(), restored_fp32, nullptr, err),
          "F2: Lossless FP32 Exp-Split + LZ4 decompress");
    check(restored_fp32.size() == ref_fp32.size() &&
          std::memcmp(restored_fp32.data(), ref_fp32.data(), ref_fp32.size() * sizeof(float)) == 0,
          "F2: Lossless FP32 Exp-Split + LZ4 is 0-ULP bit-identical");

    // Verify Exp-Split LZ4 actually compresses structured exponents (strictly smaller than raw BF16)
    GdnCompressedBlob blob_comp;
    GdnCompressParams p_comp;
    p_comp.mode = GdnCompressMode::Bf16ExpSplitLz4;
    p_comp.use_stochastic_rounding = true;
    check(gdn_compress_state(ref_fp32.data(), n_layers, s_per_layer, conv_per_layer, p_comp, blob_comp, err),
          "F2: Exp-Split LZ4 compression check");
    const size_t raw_bf16_plus_conv = n_layers * (s_per_layer * 2 + conv_per_layer * 4);
    std::printf("[F2] Exp-Split LZ4 size=%zu B vs uncompressed BF16+FP32conv=%zu B (ratio=%.2fx)\n",
                blob_comp.bytes(), raw_bf16_plus_conv, double(raw_bf16_plus_conv) / double(blob_comp.bytes()));
    check(blob_comp.bytes() < raw_bf16_plus_conv, "F2: Exp-Split LZ4 beats raw BF16 size");
}

// ============================================================================
// F5: SegPool io_pins FSM + Anti-Sawtooth Governor + O_DIRECT 64-tok Deltas
//     + Ping-Pong GDN Atomic Rollback + cancel-on-resume Chaos Test
// ============================================================================
void test_f5_segpool_iopins_and_delta_v2(const std::filesystem::path& scratch_dir) {
    // 1. SegPool V2 LinuxSegmentPoolOs(true) MADV_NOHUGEPAGE reserve/release smoke
#if defined(__linux__)
    {
        LinuxSegmentPoolOs os_v2(true);
        check(os_v2.uses_nohugepage(), "F5: SegPool V2 OS layer uses MADV_NOHUGEPAGE");
        SegmentPool real_pool(os_v2, size_t(16) << 20);
        check(real_pool.active() && real_pool.capacity() == (size_t(16) << 20), "F5: real Linux MADV_NOHUGEPAGE reserve");
        void* p = real_pool.allocate(size_t(2) << 20);
        check(p != nullptr, "F5: allocate 2 MiB from real SegPool V2");
        std::memset(p, 0x42, size_t(2) << 20);
        check(real_pool.deallocate(p, size_t(2) << 20), "F5: deallocate 2 MiB");
        check(real_pool.shrink(size_t(2) << 20) >= (size_t(2) << 20), "F5: shrink unpinned extent succeeds");
    }
#endif

    // 2. Concurrent io_pins FSM chaos test: MADV_DONTNEED MUST NEVER fire while io_pins > 0!
    {
        FakeOs os;
        SegmentPool pool(os, size_t(32) << 20);  // 16 x 2 MiB extents
        check(pool.active() && pool.extent_count() == 16, "F5: 16 extents created");

        std::atomic<bool> stop{false};
        // Shrinker thread continuously attempts MADV_DONTNEED while I/O threads hold io_pins
        std::thread shrinker([&] {
            while (!stop.load(std::memory_order_acquire)) {
                (void) pool.shrink(size_t(32) << 20);
                std::this_thread::yield();
            }
        });

        constexpr int kWorkers = 4;
        std::vector<std::thread> workers;
        for (int w = 0; w < kWorkers; ++w) {
            workers.emplace_back([&, w] {
                for (int iter = 0; iter < 60; ++iter) {
                    void* ptr = pool.allocate(size_t(2) << 20);
                    if (!ptr) { std::this_thread::yield(); continue; }
                    const uint8_t tag = static_cast<uint8_t>(0x10 + (w * 7 + iter) % 200);
                    std::memset(ptr, tag, size_t(2) << 20);
                    // Pin extent while simulating concurrent O_DIRECT write AND eviction deallocate()!
                    SegmentPool::IoExtentPin pin(&pool, ptr, size_t(2) << 20);
                    check(pin.active(), "F5: IoExtentPin active");
                    // Even if evicted/deallocated while O_DIRECT is still reading, shrink() MUST NOT wipe pages!
                    check(pool.deallocate(ptr, size_t(2) << 20), "F5: deallocate while pinned");
                    std::this_thread::sleep_for(std::chrono::microseconds(150));
                    // Verify FakeOs::release (which fills 0xA5) did NOT fire while io_pins > 0!
                    const auto* b = static_cast<const uint8_t*>(ptr);
                    check(b[0] == tag && b[(size_t(2) << 20) - 1] == tag,
                          "F5: pinned extent untouched by MADV_DONTNEED while io_pins > 0");
                    pin.release();
                }
            });
        }
        for (auto& t : workers) t.join();
        stop.store(true, std::memory_order_release);
        shrinker.join();

        std::printf("[F5] io_pins chaos: skipped_pinned_releases=%llu, violations=%llu, total_io_pins=%llu\n",
                    (unsigned long long) pool.skipped_pinned_releases(),
                    (unsigned long long) pool.madv_dontneed_while_pinned_violations(),
                    (unsigned long long) pool.total_io_pins());
        check(pool.madv_dontneed_while_pinned_violations() == 0, "F5: ZERO MADV_DONTNEED violations while io_pins > 0");
        check(pool.skipped_pinned_releases() > 0, "F5: shrink actually encountered and protected pinned extents");
        check(pool.total_io_pins() == 0, "F5: zero leaked io_pins after chaos");
        (void) pool.shrink(size_t(32) << 20); check(pool.resident_bytes() == 0, "F5: post-drain shrink leaves 0 resident bytes");
    }

    // 3. Anti-Sawtooth MemAvailable Governor (12 GiB F5 cap, 16 GiB floor, 2 GiB hysteresis)
    {
        SegPoolMemoryGovernor::Config cfg;
        cfg.floor_bytes = uint64_t(16) << 30;
        cfg.hysteresis_bytes = uint64_t(2) << 30;
        cfg.min_budget_bytes = uint64_t(8) << 30;
        cfg.max_budget_bytes = uint64_t(12) << 30;  // F5 12 GiB cap
        SegPoolMemoryGovernor gov(cfg);

        auto d1 = gov.evaluate(uint64_t(22) << 30, uint64_t(10) << 30);
        check(d1.state == SegPoolMemoryGovernor::State::Normal && d1.allow_admit && d1.effective_budget == (uint64_t(12) << 30),
              "F5: Governor Normal at 22 GiB MemAvailable");

        // Dip to 17 GiB (inside [16, 18) hysteresis band) -> FreezeAdmit, NO thrash eviction!
        auto d2 = gov.evaluate(uint64_t(17) << 30, uint64_t(10) << 30);
        check(d2.state == SegPoolMemoryGovernor::State::FreezeAdmit && !d2.allow_admit && d2.evict_target_bytes == 0,
              "F5: Governor FreezeAdmit at 17 GiB (no thrash eviction)");

        // Dip to 15 GiB (< 16 GiB floor) -> Evict!
        auto d3 = gov.evaluate(uint64_t(15) << 30, uint64_t(10) << 30);
        check(d3.state == SegPoolMemoryGovernor::State::Evict && d3.evict_target_bytes > 0,
              "F5: Governor Evict below 16 GiB floor");

        // Bounce to 16.5 GiB (below recover_line=17 GiB) -> stays in Evict (no sawtooth flap!)
        auto d4 = gov.evaluate((uint64_t(16) << 30) + (uint64_t(512) << 20), uint64_t(9) << 30);
        check(d4.state == SegPoolMemoryGovernor::State::Evict, "F5: Governor holds Evict until recover_line (17 GiB)");

        // Recover to 17.5 GiB -> transitions cleanly to FreezeAdmit, then 18.5 GiB -> Normal
        auto d5 = gov.evaluate((uint64_t(17) << 30) + (uint64_t(512) << 20), uint64_t(9) << 30);
        check(d5.state == SegPoolMemoryGovernor::State::FreezeAdmit, "F5: Governor moves to FreezeAdmit at 17.5 GiB");
        auto d6 = gov.evaluate((uint64_t(18) << 30) + (uint64_t(512) << 20), uint64_t(9) << 30);
        check(d6.state == SegPoolMemoryGovernor::State::Normal && d6.allow_admit, "F5: Governor returns to Normal at 18.5 GiB");
    }

    // 4. O_DIRECT 64-tok (400 KiB) Append-Only QSA Deltas + Ping-Pong GDN Atomic Rollback + cancel-on-resume
    {
        std::filesystem::create_directories(scratch_dir);
        const std::string prefix = (scratch_dir / "sess_f5_test").string();
        const std::string lock_p = (scratch_dir / ".shard.lock").string();
        std::error_code ec;
        std::filesystem::remove(prefix + ".qsa.delta", ec);
        std::filesystem::remove(prefix + ".gdn.slots", ec);

        constexpr uint64_t chunk_bytes = kDeltaV2QsaChunkBytesQ4;  // exact 409,600 B = 400 KiB!
        constexpr uint64_t slot_bytes = uint64_t(2) << 20;         // 2 MiB test slots (same 4 KiB-aligned ping-pong logic as 48 MiB)
        std::array<uint8_t, 32> skey{};
        skey[0] = 0xAB; skey[31] = 0xCD;
        std::array<uint8_t, 32> pbase{};
        pbase[0] = 0x55;

        // Build 4 distinct 400 KiB chunks + 15 KiB st.idx_tail
        std::vector<std::vector<uint8_t>> chunks(4, std::vector<uint8_t>(chunk_bytes));
        for (size_t c = 0; c < 4; ++c) std::memset(chunks[c].data(), static_cast<int>(0x20 + c), chunk_bytes);
        std::vector<uint8_t> idx_tail(15360, 0x77);
        std::vector<uint8_t> qsa_tail(12800, 0x33);
        std::vector<uint8_t> gdn_turn1(8192, 0x11);
        std::vector<int32_t> toks_turn1 = {101, 102, 103, 104, 105};

        // Turn 1: append chunks [0, 1] -> Slot 1 (commit_seq=1)
        std::vector<const uint8_t*> d1 = {chunks[0].data(), chunks[1].data()};
        DeltaV2CommitRequest req1;
        req1.base_path_prefix = prefix;
        req1.shard_lock_path = lock_p;
        req1.commit_seq = 1;
        req1.t_leaf = 129;  // 2 * 64 + 1 (non-multiple of 4 -> tests idx_tail!)
        req1.already_committed_chunks = 0;
        req1.qsa_chunk_bytes = chunk_bytes;
        req1.slot_bytes = slot_bytes;
        req1.model_fp = 0x1111222233334444ULL;
        req1.config_fp = 0x5555666677778888ULL;
        req1.session_key = skey;
        req1.parent_base_key = pbase;
        req1.delta_qsa_chunks = &d1;
        req1.gdn_payload = gdn_turn1.data();
        req1.gdn_payload_bytes = gdn_turn1.size();
        req1.idx_tail = idx_tail.data();
        req1.idx_tail_bytes = idx_tail.size();
        req1.qsa_tail = qsa_tail.data();
        req1.qsa_tail_bytes = qsa_tail.size();
        req1.token_ids = toks_turn1.data();
        req1.token_count = toks_turn1.size();

        const auto c1 = nvme_delta_v2_commit(req1);
        check(c1.ok && c1.slot_written == 1 && c1.qsa_chunks_appended == 2 && c1.bytes_written_qsa == kDeltaV2SlotHeaderBytes + 2 * chunk_bytes,
              "F5: Turn 1 O_DIRECT append (2 x 400 KiB chunks -> Slot 1)");
        std::printf("[F5] Turn 1 O_DIRECT used_direct=%d qsa_bytes=%llu gdn_bytes=%llu\n",
                    c1.used_direct ? 1 : 0, (unsigned long long) c1.bytes_written_qsa, (unsigned long long) c1.bytes_written_gdn);

        // Turn 2: append ONLY delta chunks [2, 3] -> Slot 0 (commit_seq=2)
        std::vector<const uint8_t*> d2 = {chunks[2].data(), chunks[3].data()};
        std::vector<uint8_t> gdn_turn2(8192, 0x22);
        std::vector<int32_t> toks_turn2 = {101, 102, 103, 104, 105, 206, 207};
        DeltaV2CommitRequest req2 = req1;
        req2.commit_seq = 2;
        req2.t_leaf = 258;
        req2.already_committed_chunks = 2;
        req2.delta_qsa_chunks = &d2;
        req2.gdn_payload = gdn_turn2.data();
        req2.token_ids = toks_turn2.data();
        req2.token_count = toks_turn2.size();

        const auto c2 = nvme_delta_v2_commit(req2);
        check(c2.ok && c2.slot_written == 0 && c2.qsa_chunks_appended == 2 && c2.bytes_written_qsa == 2 * chunk_bytes,
              "F5: Turn 2 delta-only append (2 new 400 KiB chunks -> Slot 0)");

        // Restore verifies Turn 2 (commit_seq=2, 4 chunks, exact idx_tail)
        const auto r2 = nvme_delta_v2_restore(prefix, req1.model_fp, req1.config_fp, &skey, slot_bytes);
        check(r2.ok && !r2.rolled_back_to_prev_slot && r2.commit_seq == 2 && r2.slot_used == 0 &&
              r2.committed_qsa_chunks == 4 && r2.qsa_chunks_flat.size() == 4 * chunk_bytes &&
              r2.idx_tail == idx_tail && r2.token_ids == toks_turn2 && r2.gdn_payload == gdn_turn2,
              "F5: Turn 2 full O_DIRECT delta + Ping-Pong restore verified");
        check(r2.qsa_chunks_flat[0] == 0x20 && r2.qsa_chunks_flat[3 * chunk_bytes] == 0x23,
              "F5: All 4 QSA chunks intact across append turns");

        // Simulate cancel-on-resume mid-commit (#9521)
        std::atomic<bool> cancel_flag{true};
        DeltaV2CommitRequest req_cancel = req2;
        req_cancel.commit_seq = 3;
        req_cancel.cancel = &cancel_flag;
        const auto cc = nvme_delta_v2_commit(req_cancel);
        check(!cc.ok && cc.cancelled, "F5: cancel-on-resume aborted commit cleanly");

        // Simulate torn write / corruption of Slot 0 (commit_seq=2) -> atomic rollback to Slot 1 (commit_seq=1)!
        {
            std::fstream fs(prefix + ".gdn.slots", std::ios::in | std::ios::out | std::ios::binary);
            check(fs.good(), "F5: open gdn.slots to inject torn write");
            fs.seekp(kDeltaV2SlotHeaderBytes + 64);  // corrupt payload inside Slot 0
            const char bad[8] = {'X', 'X', 'X', 'X', 'X', 'X', 'X', 'X'};
            fs.write(bad, 8);
            fs.flush();
        }
        const auto r_rb = nvme_delta_v2_restore(prefix, req1.model_fp, req1.config_fp, &skey, slot_bytes);
        check(r_rb.ok && r_rb.rolled_back_to_prev_slot && r_rb.commit_seq == 1 && r_rb.slot_used == 1 &&
              r_rb.committed_qsa_chunks == 2 && r_rb.token_ids == toks_turn1 && r_rb.gdn_payload == gdn_turn1,
              "F5: torn Slot 0 CRC mismatch atomically rolled back to valid Slot 1 (commit_seq=1)");

        std::filesystem::remove(prefix + ".qsa.delta", ec);
        std::filesystem::remove(prefix + ".gdn.slots", ec);
        std::filesystem::remove(lock_p, ec);
    }
}

// ============================================================================
// FlatCacheRingTable (1.5 MiB) + TbwWriteGovernor (150/300 GB/d) +
// #9486/#9703 Transactional put() + #9744 Unblocked BackgroundWriter Resume
// ============================================================================
void test_flat_ring_tbw_and_upstream_fixes() {
    // 1. FlatCacheRingTable 1.5 MiB exact footprint + decay score
    FlatCacheRingTable ring;
    check(ring.table_bytes() == 65536 * 24, "FlatCacheRingTable is exactly 1.5 MiB (65536 x 24 B)");
    const uint64_t k1 = FlatCacheRingTable::hash_key("session_alpha");
    check(ring.touch(k1, 16384, 102400, false, 1000) == 1, "1st hit == 1 (ghost)");
    check(ring.touch(k1, 16384, 102400, false, 1010) == 2, "2nd hit == 2 (eligible)");
    const uint64_t s_hot_base = FlatCacheRingTable::decay_score(4, 16384, 100ULL << 20, true, 1000, 1000);
    const uint64_t s_cold_leaf = FlatCacheRingTable::decay_score(1, 16384, 100ULL << 20, false, 1000, 2200);
    check(s_hot_base > s_cold_leaf, "Hot base outscores cold leaf under integer decay score");

    // 2. TbwWriteGovernor (150 GB/day soft / 300 GB/day hard)
    TbwWriteGovernor tbw;
#ifdef STRATA_Q4_OPT
    tbw.set_force_ram_only_path("");
#endif
    constexpr uint64_t GB = 1000ULL * 1000ULL * 1000ULL;
    const uint64_t t0 = 100000;
    check(tbw.regime(t0) == TbwWriteGovernor::Regime::Green, "TBW starts Green");
    check(tbw.allow_write(true, 4096, 1, 50ULL << 20, t0), "Green: base >= 4096 allowed");
    check(!tbw.allow_write(true, 2048, 1, 50ULL << 20, t0), "Green: base < 4096 blocked");
    check(!tbw.allow_write(false, 12288, 1, 100ULL << 20, t0), "Green: 1-hit leaf blocked (ghost)");
    check(tbw.allow_write(false, 12288, 2, 100ULL << 20, t0), "Green: 2-hit 12K leaf allowed");

    tbw.record_write(160 * GB, false, t0);
    check(tbw.regime(t0) == TbwWriteGovernor::Regime::Soft, "TBW enters Soft at 160 GB/day");
    check(!tbw.allow_write(false, 16384, 2, 100ULL << 20, t0), "Soft: 16K 2-hit leaf blocked (needs >=32K & >=3 hits)");
    check(tbw.allow_write(false, 32768, 3, 100ULL << 20, t0), "Soft: 32K 3-hit leaf allowed");
    check(tbw.soft_pace_delay_ms(false, 1740000, t0) == 1000, "Soft: leaf writer paced to 1.74 MB/s");
    check(tbw.soft_pace_delay_ms(true, 50ULL << 20, t0) == 0, "Soft: immutable base unthrottled");

    tbw.record_write(150 * GB, false, t0);  // total 310 GB/day -> Hard
    check(tbw.regime(t0) == TbwWriteGovernor::Regime::Hard, "TBW enters Hard at 310 GB/day");
    check(!tbw.allow_write(false, 65536, 10, 100ULL << 20, t0), "Hard: mutable leaf writes frozen (0 B)");
    check(tbw.allow_write(true, 8192, 1, 1 * GB, t0), "Hard: unseen >= 8K base allowed under 16 GB/day trickle");

    // 3. #9486/#9703 Transactional ConversationCache::put() preserves existing entries on refusal
    {
        ConversationCache cache(4096, 1, 0);
        SavedConversation a;
        a.live.ids = {1, 2, 3, 4};
        ConversationCheckpoint pin;
        pin.ids = {1, 2}; pin.pinned = true;
        a.checkpoints.push_back(pin);
        a.live.gdn.resize(256, 0x11);
        uint64_t ser_a = 0;
        check(cache.put(std::move(a), 0, &ser_a) && cache.size() == 1, "#9486: put pinned entry A succeeds");

        SavedConversation b;
        b.live.ids = {9, 8, 7, 6};
        b.live.gdn.resize(256, 0x22);
        check(!cache.put(std::move(b), 0), "#9703: put B refused when slot is pinned");
        check(cache.size() == 1 && cache.find(ser_a) != nullptr && cache.find(ser_a)->live.ids.size() == 4,
              "#9703: existing pinned entry A preserved intact on refusal");
    }

    // 4. #9744 BackgroundWriter unblocked resume: claim queued C without waiting for unrelated slow write D!
    {
        std::atomic<bool> d_started{false};
        std::atomic<bool> release_d{false};
        BackgroundWriter<int> bw([&](const int& item) -> uint64_t {
            if (item == 100) {  // slow unrelated write D
                d_started.store(true, std::memory_order_release);
                while (!release_d.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }
            return static_cast<uint64_t>(item);
        });
        bw.push(100);  // D starts in flight and blocks
        while (!d_started.load(std::memory_order_acquire)) std::this_thread::yield();
        bw.push(200);  // C sits in queue behind D

        const auto t_start = std::chrono::steady_clock::now();
        auto claimed = bw.take_queued_matching([](const int& x) { return x == 200; });
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_start).count();
        check(claimed.has_value() && *claimed == 200 && elapsed_ms < 50,
              "#9744: resumed queued C immediately without blocking on unrelated in-flight D");

        // wait_inflight_if for non-matching key returns immediately too!
        const bool waited = bw.wait_inflight_if([](const int& x) { return x == 999; });
        check(!waited, "#9744: wait_inflight_if does not block on unrelated in-flight D");

        release_d.store(true, std::memory_order_release);
        bw.wait_idle();
    }
}

}  // namespace

void test_prompt_ckpt_segpool_v2_wiring() {
#ifdef STRATA_Q4_OPT
    constexpr uint64_t GiB = uint64_t(1) << 30;
    constexpr uint64_t MiB = uint64_t(1) << 20;
    strata::core::SegPoolMemoryGovernor gov;

    // 1. MemAvailable < 18 GiB MUST reject (#9153 hard floor, zero swap risk).
    {
        const auto r = strata::core::check_prompt_ckpt_segpool_budget(
            gov, /*segpool_v2_on=*/true, /*segpool_active=*/true, /*ckpt_pool_on=*/true,
            17 * GiB + 512 * MiB, 4 * GiB, 2 * GiB, 32 * GiB, 32 * GiB, 2 * GiB, 128 * MiB, 128 * MiB);
        check(!r.allow && !r.mem_ok, "#9153+SegPoolV2: rejects when MemAvailable < 18 GiB");
    }
    // 2. SegPool V2 ON but SegPool inactive MUST reject (zero external heap fallback).
    {
        const auto r = strata::core::check_prompt_ckpt_segpool_budget(
            gov, /*segpool_v2_on=*/true, /*segpool_active=*/false, /*ckpt_pool_on=*/true,
            40 * GiB, 0, 0, 0, 32 * GiB, 0, 0, 128 * MiB);
        check(!r.allow && r.mem_ok && !r.pool_ok, "#9153+SegPoolV2: rejects when SegPool arena inactive (zero external heap)");
    }
    // 3. SegPool V2 ON, MemAvailable = 40 GiB, within dynamic budget -> admitted!
    {
        const auto r = strata::core::check_prompt_ckpt_segpool_budget(
            gov, /*segpool_v2_on=*/true, /*segpool_active=*/true, /*ckpt_pool_on=*/false,
            40 * GiB, 10 * GiB, 8 * GiB, 32 * GiB, 4 * GiB, 8 * GiB, 256 * MiB, 128 * MiB);
        check(r.allow && r.mem_ok && r.pool_ok && r.effective_budget == 32 * GiB,
              "#9153+SegPoolV2: admits inside dynamic 32 GiB SegPool V2 budget even on PP4");
    }
    // 4. SegPool V2 ON, live + active_checks + ckpt_est exceeds dynamic effective_budget -> rejected!
    {
        // MemAvailable=20 GiB, resident=6 GiB -> eff_budget = 20+6-16 = 10 GiB.
        // live=9.8 GiB + active_checks=256 MiB + ckpt_est=128 MiB > 10 GiB -> reject!
        const auto r = strata::core::check_prompt_ckpt_segpool_budget(
            gov, /*segpool_v2_on=*/true, /*segpool_active=*/true, /*ckpt_pool_on=*/true,
            20 * GiB, 6 * GiB, 9 * GiB + 800 * MiB, 32 * GiB, 32 * GiB, 9 * GiB + 800 * MiB, 256 * MiB, 128 * MiB);
        check(!r.allow && r.mem_ok && !r.pool_ok && r.effective_budget == 10 * GiB,
              "#9153+SegPoolV2: rejects when live + active_checks + ckpt_est exceeds dynamic budget");
    }
    // 5. SegPool V2 ON, resident warm idle pages at 32 GiB clamp -> admits AND flags need_shrink!
    {
        // MemAvailable=30 GiB, resident=32 GiB -> eff_budget = clamp(30+32-16, 8, 32) = 32 GiB;
        // live=2 GiB (30 GiB warm idle): live+ckpt fits, resident+ckpt > 32 GiB -> need_shrink=true!
        const auto r = strata::core::check_prompt_ckpt_segpool_budget(
            gov, /*segpool_v2_on=*/true, /*segpool_active=*/true, /*ckpt_pool_on=*/true,
            30 * GiB, 32 * GiB, 2 * GiB, 32 * GiB, 32 * GiB, 2 * GiB, 0, 128 * MiB);
        check(r.allow && r.need_shrink && r.effective_budget == 32 * GiB,
              "#9153+SegPoolV2: flags need_shrink when warm idle pages occupy budget headroom");
    }
    // 6. Legacy mode (SegPool V2 OFF): requires ckpt_pool_on and conv_cache_budget.
    {
        const auto r_off = strata::core::check_prompt_ckpt_segpool_budget(
            gov, /*segpool_v2_on=*/false, /*segpool_active=*/false, /*ckpt_pool_on=*/false,
            40 * GiB, 0, 0, 0, 4 * GiB, 1 * GiB, 0, 128 * MiB);
        check(!r_off.allow && !r_off.pool_ok, "#9153 legacy: rejects when ckpt_pool off");
        const auto r_on = strata::core::check_prompt_ckpt_segpool_budget(
            gov, /*segpool_v2_on=*/false, /*segpool_active=*/false, /*ckpt_pool_on=*/true,
            40 * GiB, 0, 0, 0, 4 * GiB, 1 * GiB, 0, 128 * MiB);
        check(r_on.allow && r_on.pool_ok, "#9153 legacy: admits when ckpt_pool on and within budget");
    }
#endif
}

void test_qsa_delta_integrity_and_pin_shrink_race(const std::filesystem::path& scratch_dir) {
    // 1. Concurrent pin_io() vs shrink() on a shared 2 MiB extent (zero MADV_DONTNEED-while-pinned violations)
    {
        strata::core::SegmentPool pool(strata::core::segment_pool_os_v2(), size_t(16) << 20);
        check(pool.active(), "P1-race: SegPool active");
        void* a = pool.allocate(size_t(512) << 10);
        void* b = pool.allocate(size_t(512) << 10);
        check(a && b, "P1-race: two 512 KiB allocations on shared 2 MiB extent");
        pool.deallocate(b, size_t(512) << 10);
        std::atomic<bool> stop{false};
        std::thread shrinker([&] {
            while (!stop.load(std::memory_order_acquire)) {
                (void) pool.shrink(size_t(2) << 20);
                void* tmp = pool.allocate(size_t(512) << 10);
                if (tmp) pool.deallocate(tmp, size_t(512) << 10);
            }
        });
        for (int i = 0; i < 2000; ++i) {
            strata::core::SegmentPool::IoExtentPin pin(&pool, a, size_t(512) << 10);
            check(pin.active(), "P1-race: pin active");
        }
        stop.store(true, std::memory_order_release);
        shrinker.join();
        pool.deallocate(a, size_t(512) << 10);
        check(pool.madv_dontneed_while_pinned_violations() == 0,
              "P1-race: zero MADV_DONTNEED-while-pinned violations under concurrent pin_io()/shrink()");
    }
    // 2. .qsa.delta corruption rejection (CRC32C + magic/header) & shard_lock_path on restore
    {
        std::error_code ec;
        std::filesystem::create_directories(scratch_dir, ec);
        const std::string pfx = (scratch_dir / "qsa_integrity_test").string();
        const std::string lock_p = (scratch_dir / ".shard.lock").string();
        std::filesystem::remove(pfx + ".qsa.delta", ec);
        std::filesystem::remove(pfx + ".gdn.slots", ec);
        std::vector<uint8_t> c0(4096, 0x3Au);
        std::vector<const uint8_t*> ptrs = {c0.data()};
        std::vector<uint8_t> gdn(256, 0x11u);
        std::vector<int32_t> toks(64, 7);
        std::array<uint8_t, 32> sk{}; sk[0] = 0x55;
        strata::core::DeltaV2CommitRequest req{};
        req.base_path_prefix = pfx;
        req.shard_lock_path = lock_p;
        req.commit_seq = 1;
        req.t_leaf = 64;
        req.already_committed_chunks = 0;
        req.qsa_chunk_bytes = 4096;
        req.slot_bytes = 64 * 1024;
        req.model_fp = 0x12345678ULL;
        req.config_fp = 0x87654321ULL;
        req.session_key = sk;
        req.delta_qsa_chunks = &ptrs;
        req.gdn_payload = gdn.data();
        req.gdn_payload_bytes = gdn.size();
        req.token_ids = toks.data();
        req.token_count = toks.size();
        auto cr = strata::core::nvme_delta_v2_commit(req);
        check(cr.ok && cr.qsa_crc32c != 0, "P1-integrity: commit succeeds with non-zero qsa_crc32c");
        auto rr_ok = strata::core::nvme_delta_v2_restore(pfx, req.model_fp, req.config_fp, &sk, req.slot_bytes, nullptr, lock_p);
        check(rr_ok.ok && rr_ok.qsa_chunks_flat.size() == 4096 && rr_ok.qsa_chunks_flat[0] == 0x3Au,
              "P1-integrity: locked restore succeeds on valid .qsa.delta");
        // Corrupt a payload byte in .qsa.delta (at offset 4096 + 16)
        {
            std::FILE* f = std::fopen((pfx + ".qsa.delta").c_str(), "r+b");
            check(f != nullptr, "P1-integrity: open qsa.delta for corruption test");
            if (f) {
                std::fseek(f, 4096 + 16, SEEK_SET);
                uint8_t bad = 0xFF;
                std::fwrite(&bad, 1, 1, f);
                std::fclose(f);
            }
        }
        auto rr_bad = strata::core::nvme_delta_v2_restore(pfx, req.model_fp, req.config_fp, &sk, req.slot_bytes, nullptr, lock_p);
        check(!rr_bad.ok, "P1-integrity: corrupted .qsa.delta payload rejected by CRC32C");
        std::filesystem::remove(pfx + ".qsa.delta", ec);
        std::filesystem::remove(pfx + ".gdn.slots", ec);
    }
}

int main() {
    std::error_code ec;
    const char* env_tmp = std::getenv("STRATA_TEST_TMPDIR");
    std::filesystem::path scratch = (env_tmp && env_tmp[0])
        ? (std::filesystem::path(env_tmp) / "cache_p1a_unit_test")
        : (std::filesystem::temp_directory_path(ec) / "cache_p1a_unit_test");
    test_f2_gdn_32_bounce();
    test_f5_segpool_iopins_and_delta_v2(scratch);
    test_flat_ring_tbw_and_upstream_fixes();
    test_prompt_ckpt_segpool_v2_wiring();
    test_qsa_delta_integrity_and_pin_shrink_race(scratch);

    // 3. Blocker 3 regression: SessionV2WriteOptions::stage_live_gdn_overrides writes compressed GDN
    //    with ZERO KV deep-copy (live image KV pointers/bytes untouched, round-trip matches).
    {
        std::error_code ec;
        std::filesystem::create_directories(scratch, ec);
        const std::string v2p = (scratch / "gdn_override_zero_copy.strsess").string();
        std::filesystem::remove(v2p, ec);

        strata::core::SavedConversation img{};
        img.geometry = {64, 4, 2, 16, 128, 128, 4, 4, 4, 4, 0, 0, 0, 0};
        img.layer_lo = 0;
        img.layer_hi = 2;
        img.live.ids = {10, 20, 30, 40};
        img.live.used = 4;
        img.live.gdn.assign(2048, 0x42u);
        img.kv.resize(1);
        img.kv[0].format = 1;
        img.kv[0].cells = 4;
        img.kv[0].heads = 2;
        img.kv[0].head_dim = 16;
        img.kv[0].page_size = 64;
        img.kv[0].k.resize(512);
        img.kv[0].v.resize(512);
        (void) img.kv[0].k.visit(0, 512, [](uint8_t* p, size_t n, size_t) { std::memset(p, 0xAB, n); return true; });
        (void) img.kv[0].v.visit(0, 512, [](uint8_t* p, size_t n, size_t) { std::memset(p, 0xCD, n); return true; });

        std::vector<std::vector<uint8_t>> overrides(1);
        overrides[0].assign(256, 0x7Eu);

        strata::core::SessionFileIdentity id{};
        id.model = 0xCAFE1111ULL;
        id.config = 0xBEEF2222ULL;
        strata::core::SessionV2WriteOptions wo{};
        wo.durable = false;
        wo.sync_parent_dir = false;
#ifdef STRATA_Q4_OPT
        wo.stage_live_gdn_overrides = &overrides;
#endif
        size_t wb = 0;
        std::string werr;
        check(strata::core::session_file_write_v2(v2p, img, id, wb, werr, wo),
              "B3: session_file_write_v2 with stage_live_gdn_overrides succeeds");

        strata::core::SavedConversation rd{};
        size_t rb = 0;
        std::string rerr;
        check(strata::core::session_file_read_v2(v2p, id, rd, rb, rerr),
              "B3: session_file_read_v2 reads override file");
#ifdef STRATA_Q4_OPT
        check(rd.live.gdn.size() == 256 && rd.live.gdn[0] == 0x7Eu && rd.live.gdn[255] == 0x7Eu,
              "B3: serialized GDN matches stage_live_gdn_overrides without copying SavedConversation::kv");
        check(img.live.gdn.size() == 2048 && img.live.gdn[0] == 0x42u,
              "B3: original SavedConversation::live.gdn untouched");
#endif
        std::filesystem::remove(v2p, ec);
    }

    // 4. Blocker 4 regression: Delta V2 restart/cold-miss stale-slot prevention + fixed stride & atomic resize
    {
        std::error_code ec;
        std::filesystem::create_directories(scratch, ec);
        const std::string pfx = (scratch / "delta_v2_restart_resize_test").string();
        const std::string lock_p = (scratch / ".shard.lock").string();
        std::filesystem::remove(pfx + ".qsa.delta", ec);
        std::filesystem::remove(pfx + ".gdn.slots", ec);

        auto make_conv = [](size_t n_toks, uint8_t fill_byte, size_t gdn_bytes) {
            strata::core::SavedConversation sc{};
            sc.geometry = {64, 4, 2, 16, 128, 128, 4, 4, 4, 4, 0, 0, 0, 0};
            sc.layer_lo = 0;
            sc.layer_hi = 2;
            sc.live.ids.resize(n_toks);
            for (size_t i = 0; i < n_toks; ++i) sc.live.ids[i] = static_cast<int32_t>(100 + i);
            sc.live.used = n_toks;
            sc.live.gdn.assign(gdn_bytes, fill_byte);
            sc.kv.resize(1);
            sc.kv[0].format = 1;
            sc.kv[0].cells = static_cast<int64_t>(n_toks);
            sc.kv[0].heads = 2;
            sc.kv[0].head_dim = 16;
            sc.kv[0].page_size = 64;
            const size_t kv_sz = n_toks * 64;
            sc.kv[0].k.resize(kv_sz);
            sc.kv[0].v.resize(kv_sz);
            (void) sc.kv[0].k.visit(0, kv_sz, [fill_byte](uint8_t* p, size_t n, size_t) { std::memset(p, fill_byte, n); return true; });
            (void) sc.kv[0].v.visit(0, kv_sz, [fill_byte](uint8_t* p, size_t n, size_t) { std::memset(p, fill_byte ^ 0x55u, n); return true; });
            return sc;
        };

        strata::core::SessionFileIdentity id{};
        id.model = 0x11223344ULL;
        id.config = 0x55667788ULL;
        const std::string skey(64, 'a');

#ifdef STRATA_Q4_OPT
        strata::core::spill_v2_detail::DeltaSessionState st{};
        size_t bw = 0;
        std::string err;
        // Turn 1 -> Slot 1 (commit_seq=1), Turn 2 -> Slot 0 (commit_seq=2)
        auto conv1 = make_conv(64, 0x11u, 1024);
        check(strata::core::spill_v2_detail::write_conversation_delta_v2(
                  pfx, lock_p, conv1, id, skey, "", st, nullptr, nullptr, bw, err),
              "B4: Turn 1 commit_seq=1 succeeds");
        check(st.commit_seq == 1 && st.committed_chunks == 1, "B4: Turn 1 state seq=1 chunks=1");

        auto conv2 = make_conv(128, 0x22u, 1024);
        check(strata::core::spill_v2_detail::write_conversation_delta_v2(
                  pfx, lock_p, conv2, id, skey, "", st, nullptr, nullptr, bw, err),
              "B4: Turn 2 commit_seq=2 succeeds");
        check(st.commit_seq == 2 && st.committed_chunks == 2, "B4: Turn 2 state seq=2 chunks=2");

        // Simulate server restart: delta_sessions_ is EMPTY (fresh st_cold{}), commit Turn 3 directly!
        strata::core::spill_v2_detail::DeltaSessionState st_cold{};
        auto conv3 = make_conv(192, 0x33u, 1024);
        check(strata::core::spill_v2_detail::write_conversation_delta_v2(
                  pfx, lock_p, conv3, id, skey, "", st_cold, nullptr, nullptr, bw, err),
              "B4: Cold-miss Turn 3 commit after restart succeeds");
        check(st_cold.commit_seq == 3, "B4: Cold-miss probed disk_seq=2 and committed seq=3 (>2)");

        // Restore must select Turn 3 (NOT stale Turn 2!) and seed DeltaSessionState
        strata::core::SavedConversation restored3{};
        strata::core::SessionV2ReadOptions ro{};
        strata::core::spill_v2_detail::DeltaSessionState seeded{};
        size_t br = 0;
        check(strata::core::spill_v2_detail::read_conversation_delta_v2(
                  pfx, lock_p, id, skey, ro, restored3, br, err, &seeded),
              "B4: Restore after cold-miss Turn 3 succeeds");
        check(restored3.live.ids.size() == 192 && seeded.commit_seq == 3 && seeded.committed_chunks == 3,
              "B4: Restored Turn 3 (no stale Slot 0 resurrection) and seeded DeltaSessionState");

        // Turn 4 using seeded state appends only 1 new chunk cleanly
        auto conv4 = make_conv(256, 0x44u, 1024);
        check(strata::core::spill_v2_detail::write_conversation_delta_v2(
                  pfx, lock_p, conv4, id, skey, "", seeded, nullptr, nullptr, bw, err),
              "B4: Turn 4 commit using seeded state succeeds");
        check(seeded.commit_seq == 4 && seeded.committed_chunks == 4, "B4: Turn 4 seq=4 chunks=4");
#endif

        // Atomic resize test on raw nvme_delta_v2_commit: small 64 KiB fixed slot grows to >64 KiB
        // cleanly via atomic tmp+rename without hiding Slot 1 or clobbering Slot 1's header!
        const std::string rpfx = (scratch / "delta_v2_atomic_resize").string();
        std::filesystem::remove(rpfx + ".qsa.delta", ec);
        std::filesystem::remove(rpfx + ".gdn.slots", ec);
        std::array<uint8_t, 32> rsk{}; rsk[0] = 0x99;
        std::vector<uint8_t> small_gdn(1024, 0x1Au);
        std::vector<int32_t> rtoks(32, 5);
        strata::core::DeltaV2CommitRequest rreq{};
        rreq.base_path_prefix = rpfx;
        rreq.shard_lock_path = lock_p;
        rreq.commit_seq = 1;
        rreq.t_leaf = 32;
        rreq.qsa_chunk_bytes = 4096;
        rreq.slot_bytes = 64 * 1024;
        rreq.model_fp = id.model;
        rreq.config_fp = id.config;
        rreq.session_key = rsk;
        rreq.gdn_payload = small_gdn.data();
        rreq.gdn_payload_bytes = small_gdn.size();
        rreq.token_ids = rtoks.data();
        rreq.token_count = rtoks.size();
        auto c1 = strata::core::nvme_delta_v2_commit(rreq);
        check(c1.ok && c1.slot_bytes_used == 64 * 1024, "B4-resize: commit 1 fixed slot_bytes=64K");

        rreq.commit_seq = 2;
        auto c2 = strata::core::nvme_delta_v2_commit(rreq);
        check(c2.ok && c2.slot_bytes_used == 64 * 1024, "B4-resize: commit 2 fixed slot_bytes=64K");

        // Now payload grows to 96 KiB (> 64 KiB fixed slot) on commit_seq = 3 (Slot 1)!
        std::vector<uint8_t> big_gdn(96 * 1024, 0x7Bu);
        rreq.commit_seq = 3;
        rreq.t_leaf = 64;
        rreq.slot_bytes = 128 * 1024;
        rreq.gdn_payload = big_gdn.data();
        rreq.gdn_payload_bytes = big_gdn.size();
        auto c3 = strata::core::nvme_delta_v2_commit(rreq);
        check(c3.ok && c3.slot_bytes_used >= 128 * 1024, "B4-resize: commit 3 atomic tmp+rename resize succeeds");

        auto rr3 = strata::core::nvme_delta_v2_restore(rpfx, id.model, id.config, &rsk, 64 * 1024, nullptr, lock_p);
        check(rr3.ok && rr3.commit_seq == 3 && rr3.gdn_payload.size() == 96 * 1024 && rr3.gdn_payload[0] == 0x7Bu,
              "B4-resize: restore after Slot 1 atomic resize finds commit_seq=3 (never hidden by old 64K stride)");

        // Subsequent small commit_seq = 4 (Slot 0) MUST preserve the new fixed slot_bytes!
        rreq.commit_seq = 4;
        rreq.slot_bytes = 64 * 1024;  // caller passes smaller hint; commit keeps file's existing slot_bytes fixed
        rreq.gdn_payload = small_gdn.data();
        rreq.gdn_payload_bytes = small_gdn.size();
        auto c4 = strata::core::nvme_delta_v2_commit(rreq);
        check(c4.ok && c4.slot_bytes_used == c3.slot_bytes_used,
              "B4-resize: commit 4 keeps resized slot_bytes fixed");
        auto rr4 = strata::core::nvme_delta_v2_restore(rpfx, id.model, id.config, &rsk, 64 * 1024, nullptr, lock_p);
        check(rr4.ok && rr4.commit_seq == 4 && rr4.slot_bytes == c3.slot_bytes_used,
              "B4-resize: restore finds commit_seq=4 with consistent stride");

        std::filesystem::remove(pfx + ".qsa.delta", ec);
        std::filesystem::remove(pfx + ".gdn.slots", ec);
        std::filesystem::remove(rpfx + ".qsa.delta", ec);
        std::filesystem::remove(rpfx + ".gdn.slots", ec);
    }

    std::printf("PASS: cache_p1a_falsifiers_test (%d checks)\n", g_checks);
    return 0;
}
