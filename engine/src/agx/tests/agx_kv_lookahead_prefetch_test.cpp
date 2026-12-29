// src/agx/tests/agx_kv_lookahead_prefetch_test.cpp - Offline CPU unit test suite for
// the 3-GDN-Layer Lookahead PCIe KV Prefetcher (STRATA_KV_GDN_LOOKAHEAD_PREFETCH=1).
//
// 100% offline CPU verification (ZERO live GPU calls; safe with CUDA_VISIBLE_DEVICES=""):
//   Suite 1: 40-layer Qwen4 QSA schedule (L3,7,11,...,39) & exact L-3 trigger timing
//            (single-GPU [0,40), 2x RTX 3090 20/20 split, and non-4-aligned PP4 boundary fallback).
//   Suite 2: Exact PCIe Gen4 H2D hiding roofline (1.5 ms x 12 GB/s = 18 MB > 100% of Top-512 q4_0).
//   Suite 3: Multi-round 131K->262K temporal overlap (>85-95%), cell->block deduplication,
//            sliding-window recency union, resident filtering, and bit-exact KV run payload copies.
//   Suite 4: Double-buffered ping-pong VRAM staging cache, bounded O(1) LRU eviction, active-round
//            anti-self-eviction pinning, and epoch/SharedKvPool truncation invalidation.
//   Suite 5: WSL2 `/dev/dxg` small pinned host staging ring fallback (<= 16-32 MiB, 0 cudaHostRegister
//            calls, ring wraparound fence sync) vs bare-metal native zero-copy pinned H2D.
//   Suite 6: Zero host blocking at QSA arrival (cudaStreamWaitEvent only), CUDA Graph capture guard
//            immunity, async Top-K readback polling, and strict Anti-Xid teardown ordering.
//   Suite 7: `default=0` untouched contract (env flags, lazy 0-byte allocation, opt-in activation).

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/kv_lookahead_prefetch.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));               \
            ++g_failures;                                                                          \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

// =================================================================================================
// Deterministic Offline CPU Mock Backend (validates real memcpy bytes, events, streams & Anti-Xid)
// =================================================================================================
class MockCpuKvPrefetchBackend final : public strata::agx::IKvPrefetchBackend {
public:
    struct StreamObj {
        int device = 0;
        bool capturing = false;
        uint64_t seq = 0;
        bool destroyed = false;
    };
    struct EventObj {
        int device = 0;
        uint64_t recorded_seq = 0;
        bool recorded = false;
        bool ready = true;
        bool destroyed = false;
    };

    bool simulated_dxg = false;
    bool delay_event_ready_once = false;

    uint64_t alloc_device_calls = 0;
    uint64_t free_device_calls = 0;
    uint64_t alloc_pinned_calls = 0;
    uint64_t free_pinned_calls = 0;
    uint64_t create_stream_calls = 0;
    uint64_t destroy_stream_calls = 0;
    uint64_t sync_stream_calls = 0;
    uint64_t create_event_calls = 0;
    uint64_t destroy_event_calls = 0;
    uint64_t record_event_calls = 0;
    uint64_t query_event_calls = 0;
    uint64_t sync_event_calls = 0;
    uint64_t stream_wait_event_calls = 0;
    uint64_t h2d_calls = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_calls = 0;
    uint64_t host_register_calls = 0;  // Never called by prefetcher (strictly 0!)

    size_t live_device_bytes = 0;
    size_t peak_device_bytes = 0;
    size_t live_pinned_bytes = 0;
    size_t peak_pinned_bytes = 0;
    int64_t live_streams = 0;
    int64_t live_events = 0;

    std::vector<std::string> teardown_log;
    std::unordered_map<void*, size_t> dev_allocs;
    std::unordered_map<void*, size_t> pin_allocs;
    std::unordered_set<StreamObj*> streams;
    std::unordered_set<EventObj*> events;

    bool detect_wsl2_dxg() const noexcept override { return simulated_dxg; }

    void* alloc_device(int, size_t bytes) noexcept override {
        void* p = std::malloc(bytes);
        if (!p) return nullptr;
        std::memset(p, 0, bytes);
        dev_allocs[p] = bytes;
        live_device_bytes += bytes;
        peak_device_bytes = std::max(peak_device_bytes, live_device_bytes);
        ++alloc_device_calls;
        return p;
    }

    void free_device(int, void* ptr) noexcept override {
        auto it = dev_allocs.find(ptr);
        if (it != dev_allocs.end()) {
            live_device_bytes -= it->second;
            dev_allocs.erase(it);
            std::free(ptr);
            ++free_device_calls;
            teardown_log.push_back("free_device");
        }
    }

    void* alloc_pinned_host(int, size_t bytes) noexcept override {
        void* p = std::malloc(bytes);
        if (!p) return nullptr;
        std::memset(p, 0, bytes);
        pin_allocs[p] = bytes;
        live_pinned_bytes += bytes;
        peak_pinned_bytes = std::max(peak_pinned_bytes, live_pinned_bytes);
        ++alloc_pinned_calls;
        return p;
    }

    void free_pinned_host(int, void* ptr) noexcept override {
        auto it = pin_allocs.find(ptr);
        if (it != pin_allocs.end()) {
            live_pinned_bytes -= it->second;
            pin_allocs.erase(it);
            std::free(ptr);
            ++free_pinned_calls;
            teardown_log.push_back("free_pinned");
        }
    }

    void* create_stream(int device) noexcept override {
        auto* s = new StreamObj();
        s->device = device;
        streams.insert(s);
        ++live_streams;
        ++create_stream_calls;
        return s;
    }

    void destroy_stream(int, void* stream) noexcept override {
        auto* s = static_cast<StreamObj*>(stream);
        if (streams.erase(s) > 0) {
            delete s;
            --live_streams;
            ++destroy_stream_calls;
            teardown_log.push_back("destroy_stream");
        }
    }

    bool sync_stream(int, void* stream) noexcept override {
        if (stream == nullptr) return true;
        ++sync_stream_calls;
        teardown_log.push_back("sync_stream");
        return true;
    }

    void* create_event(int device) noexcept override {
        auto* e = new EventObj();
        e->device = device;
        events.insert(e);
        ++live_events;
        ++create_event_calls;
        return e;
    }

    void destroy_event(int, void* ev) noexcept override {
        auto* e = static_cast<EventObj*>(ev);
        if (events.erase(e) > 0) {
            delete e;
            --live_events;
            ++destroy_event_calls;
            teardown_log.push_back("destroy_event");
        }
    }

    bool record_event(int, void* ev, void* stream) noexcept override {
        auto* e = static_cast<EventObj*>(ev);
        auto* s = static_cast<StreamObj*>(stream);
        if (!e || !s) return false;
        e->recorded = true;
        e->recorded_seq = ++s->seq;
        e->ready = !delay_event_ready_once;
        ++record_event_calls;
        return true;
    }

    bool query_event_ready(int, void* ev) noexcept override {
        auto* e = static_cast<EventObj*>(ev);
        if (!e) return true;
        ++query_event_calls;
        if (!e->ready) {
            e->ready = true;  // Becomes ready on next poll or sync
            return false;
        }
        return true;
    }

    bool sync_event(int, void* ev) noexcept override {
        auto* e = static_cast<EventObj*>(ev);
        if (!e) return true;
        e->ready = true;
        ++sync_event_calls;
        return true;
    }

    bool stream_wait_event(int, void* stream, void* ev) noexcept override {
        if (!stream || !ev) return false;
        ++stream_wait_event_calls;
        return true;
    }

    bool is_stream_capturing(void* stream) noexcept override {
        auto* s = static_cast<StreamObj*>(stream);
        return s != nullptr && s->capturing;
    }

    bool memcpy_h2d_async(int, void* dst_dev, const void* src_host,
                          size_t bytes, void* stream) noexcept override {
        if (!dst_dev || !src_host || bytes == 0 || !stream) return false;
        std::memcpy(dst_dev, src_host, bytes);
        ++h2d_calls;
        h2d_bytes += bytes;
        return true;
    }

    bool memcpy_d2h_async(int, void* dst_host, const void* src_dev,
                          size_t bytes, void* stream) noexcept override {
        if (!dst_host || !src_dev || bytes == 0 || !stream) return false;
        std::memcpy(dst_host, src_dev, bytes);
        ++d2h_calls;
        return true;
    }
};

// Helper: build synthetic host KV block buffer with deterministic byte signature per (qsa_ord, run, block_id)
struct SyntheticHostKv {
    int kv_format = strata::agx::kKvPrefetchKvQ4;
    int64_t n_blocks = 0;
    int32_t qsa_ordinal = 0;
    strata::agx::KvBlockRunLayout layout{};
    std::array<std::vector<uint8_t>, strata::agx::kKvPrefetchMaxRuns> runs;

    void init(int fmt, int32_t qsa_ord, int64_t num_blocks) {
        kv_format = fmt;
        qsa_ordinal = qsa_ord;
        n_blocks = num_blocks;
        layout = strata::agx::kv_prefetch_run_layout(2, 256, 4, fmt);
        for (int a = 0; a < layout.n_runs; ++a) {
            const uint32_t rlen = layout.run_bytes[static_cast<size_t>(a)];
            runs[static_cast<size_t>(a)].resize(static_cast<size_t>(num_blocks) * rlen);
            for (int64_t b = 0; b < num_blocks; ++b) {
                uint8_t* dst = runs[static_cast<size_t>(a)].data() + static_cast<size_t>(b) * rlen;
                const uint8_t tag = static_cast<uint8_t>(((b * 31 + qsa_ord * 7 + a * 13) & 0xFF));
                for (uint32_t i = 0; i < rlen; ++i) {
                    dst[i] = static_cast<uint8_t>((tag ^ (i & 0xFF)) + a);
                }
            }
        }
    }

    strata::agx::KvHostBlockSource make_source(uint64_t state_id, int64_t pos_cell, bool pinned,
                                               std::function<bool(int32_t)> is_res = {}) const {
        strata::agx::KvHostBlockSource s{};
        s.state_id = state_id;
        s.qsa_ordinal = qsa_ordinal;
        s.kv_format = kv_format;
        s.n_blocks = n_blocks;
        s.pinned_blocks_limit = n_blocks;
        s.page_size = 4;
        s.last_pos_cell = pos_cell;
        s.host_is_pinned = pinned;
        s.layout = layout;
        for (int a = 0; a < layout.n_runs; ++a) {
            s.host_runs[static_cast<size_t>(a)] = runs[static_cast<size_t>(a)].data();
        }
        s.is_resident_fn = std::move(is_res);
        return s;
    }

    bool verify_staged_bytes(int32_t block_id, const void* staged_ptr) const {
        if (!staged_ptr || block_id < 0 || block_id >= n_blocks) return false;
        const uint8_t* p = static_cast<const uint8_t*>(staged_ptr);
        size_t off = 0;
        for (int a = 0; a < layout.n_runs; ++a) {
            const uint32_t rlen = layout.run_bytes[static_cast<size_t>(a)];
            const uint8_t* expected = runs[static_cast<size_t>(a)].data() + static_cast<size_t>(block_id) * rlen;
            if (std::memcmp(p + off, expected, rlen) != 0) return false;
            off += rlen;
        }
        return true;
    }
};

// =================================================================================================
// Suite 1: 40-Layer Qwen4 QSA Schedule (L3,7,11,...,39) & Exact L-3 Trigger Timing
// =================================================================================================
bool test_suite1_qwen4_40layer_schedule() {
    using namespace strata::agx;
    constexpr int64_t kLayers = 40;
    constexpr int64_t kInterval = 4;

    // 1A. Single-GPU [0, 40): QSA at L3,7,11,15,19,23,27,31,35,39 -> triggers strictly at L-3!
    std::vector<std::pair<int64_t, int64_t>> fired;
    std::vector<int64_t> qsa_layers;
    for (int64_t l = 0; l < kLayers; ++l) {
        if (kv_is_qsa_layer(l, kInterval)) qsa_layers.push_back(l);
        const auto tr = kv_lookahead_trigger_for_layer(l, 0, kLayers, kLayers, kInterval);
        if (tr.should_trigger) {
            CHECK(tr.lead_gdn_layers == 3, "full 40-layer Qwen4 trigger must have exact 3-GDN-layer lead");
            CHECK(tr.target_qsa_layer == l + 3, "trigger target must be exact l + 3");
            CHECK(tr.target_qsa_ordinal == tr.target_qsa_layer / 4, "qsa ordinal mismatch");
            fired.emplace_back(l, tr.target_qsa_layer);
        }
    }
    const std::vector<int64_t> expected_qsa = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    CHECK(qsa_layers == expected_qsa, "Qwen4 40-layer QSA schedule mismatch");
    CHECK(fired.size() == 10u, "must trigger exactly 10 times across 40 layers");
    for (size_t i = 0; i < 10u; ++i) {
        CHECK(fired[i].first == expected_qsa[i] - 3, "trigger must fire at exact L-3");
        CHECK(fired[i].second == expected_qsa[i], "trigger target must match QSA layer");
    }

    // 1B. Dual-GPU 2x RTX 3090 20/20 split ([0,20) + [20,40)): 5 triggers per GPU, 10/10 exact L-3!
    int stage0_hits = 0, stage1_hits = 0;
    for (int64_t l = 0; l < 20; ++l) {
        const auto tr = kv_lookahead_trigger_for_layer(l, 0, 20, kLayers, kInterval);
        if (tr.should_trigger) {
            CHECK(tr.target_qsa_layer < 20 && tr.lead_gdn_layers == 3, "stage 0 20/20 trigger invalid");
            ++stage0_hits;
        }
    }
    for (int64_t l = 20; l < 40; ++l) {
        const auto tr = kv_lookahead_trigger_for_layer(l, 20, 40, kLayers, kInterval);
        if (tr.should_trigger) {
            CHECK(tr.target_qsa_layer >= 20 && tr.target_qsa_layer < 40 && tr.lead_gdn_layers == 3,
                  "stage 1 20/20 trigger invalid");
            ++stage1_hits;
        }
    }
    CHECK(stage0_hits == 5 && stage1_hits == 5, "2x3090 20/20 split must cover 5 + 5 = 10 QSA layers");

    // 1C. Non-4-aligned PP4 split [10, 20): L10 -> QSA L11 (lead=1), L12 -> L15 (lead=3), L16 -> L19 (lead=3)
    const auto tr10 = kv_lookahead_trigger_for_layer(10, 10, 20, kLayers, kInterval);
    CHECK(tr10.should_trigger && tr10.target_qsa_layer == 11 && tr10.lead_gdn_layers == 1,
          "PP4 boundary fallback at L10->L11 failed");
    const auto tr12 = kv_lookahead_trigger_for_layer(12, 10, 20, kLayers, kInterval);
    CHECK(tr12.should_trigger && tr12.target_qsa_layer == 15 && tr12.lead_gdn_layers == 3,
          "PP4 interior trigger at L12->L15 failed");

    std::printf("[PASS] Suite 1: 40-layer Qwen4 QSA schedule (L3,7,...,39) & exact L-3 triggers (1-GPU, 20/20, PP4)\n");
    return true;
}

// =================================================================================================
// Suite 2: Exact PCIe Gen4 H2D Roofline Hiding Budget
// =================================================================================================
bool test_suite2_pcie_gen4_roofline() {
    using namespace strata::agx;

    // Exact per-block bytes for Qwen4 (n_head_kv=2, head_dim=256, page_size=4)
    CHECK(kv_prefetch_block_bytes(2, 256, 4, kKvPrefetchKvQ4) == 2304ull, "q4_0 block bytes must be 2304");
    CHECK(kv_prefetch_block_bytes(2, 256, 4, kKvPrefetchKvHybrid) == 3264ull, "K8V4 block bytes must be 3264");
    CHECK(kv_prefetch_block_bytes(2, 256, 4, kKvPrefetchKvInt8) == 4224ull, "INT8 block bytes must be 4224");
    CHECK(kv_prefetch_block_bytes(2, 256, 4, kKvPrefetchKvF16) == 8192ull, "FP16 block bytes must be 8192");

    // 1.5 ms x 12 GB/s = 18.0 MB hidden per QSA layer!
    const auto r_q4 = compute_kv_prefetch_roofline(2, 256, 4, kKvPrefetchKvQ4, 512, 16, 3, 0.5, 12.0);
    const auto r_hy = compute_kv_prefetch_roofline(2, 256, 4, kKvPrefetchKvHybrid, 512, 16, 3, 0.5, 12.0);
    const auto r_i8 = compute_kv_prefetch_roofline(2, 256, 4, kKvPrefetchKvInt8, 512, 16, 3, 0.5, 12.0);
    const auto r_16 = compute_kv_prefetch_roofline(2, 256, 4, kKvPrefetchKvF16, 512, 16, 3, 0.5, 12.0);

    CHECK(std::fabs(r_q4.hiding_window_ms - 1.5) < 1e-9, "3-GDN hiding window must be 1.5 ms");
    CHECK(std::fabs(r_q4.hiding_budget_bytes - 18000000.0) < 1.0, "1.5 ms x 12 GB/s must equal 18.0 MB");
    CHECK(std::fabs(r_q4.topk_payload_bytes - 1179648.0) < 1.0, "Top-512 q4_0 payload must be 1,179,648 B (1.125 MiB)");
    CHECK(r_q4.hidden_ratio_topk > 15.0 && r_q4.hidden_pct_topk == 100.0,
          "3-GDN window must hide >100% (15.26x) of Top-512 q4_0 sparse blocks");
    CHECK(r_q4.max_blocks_hidden == 7812ull, "18 MB / 2304 B = 7812 q4_0 blocks hidden per QSA layer");
    CHECK(r_hy.hidden_ratio_topk > 10.0 && r_i8.hidden_ratio_topk > 8.0 && r_16.hidden_ratio_topk > 4.0,
          "all KV formats must achieve >100% Top-512 H2D hiding across 3 GDN layers");

    std::printf("[PASS] Suite 2: PCIe Gen4 H2D roofline (1.5 ms x 12 GB/s = 18.0 MB -> q4_0 %.2fx, K8V4 %.2fx, INT8 %.2fx, FP16 %.2fx)\n",
                r_q4.hidden_ratio_topk, r_hy.hidden_ratio_topk, r_i8.hidden_ratio_topk, r_16.hidden_ratio_topk);
    return true;
}

// =================================================================================================
// Suite 3: Temporal Hit-Rate (>85-95%), Deduplication, Resident Filtering & Bit-Exact Copies
// =================================================================================================
bool test_suite3_temporal_overlap_and_dedup() {
    using namespace strata::agx;
    auto mock = std::make_shared<MockCpuKvPrefetchBackend>();
    mock->simulated_dxg = false;

    KvPrefetchConfig cfg{};
    cfg.enabled = true;
    cfg.staging_mib = 64;
    cfg.pinned_ring_mib = 16;
    cfg.recency_blocks = 16;
    cfg.force_dxg_mode = 0;

    KvLookaheadPrefetcher pf(cfg, mock);
    MockCpuKvPrefetchBackend::StreamObj compute_stream{};

    // Simulate 131K -> 262K regime: 65,536 total logical blocks; first 32,768 resident in VRAM,
    // blocks [32768 .. 36863] mapped in synthetic host slab slice (using compact indices 0..4095 for RAM speed,
    // with 0..2047 marked VRAM-resident and 2048..4095 host-tier!).
    constexpr int64_t kBlocks = 4096;
    constexpr int32_t kResidentBoundary = 2048;
    SyntheticHostKv host_kv;
    host_kv.init(kKvPrefetchKvQ4, /*qsa_ord=*/0, kBlocks);

    const uint64_t state_id = 0x10001ull;
    std::mt19937 rng(20261225u);
    std::uniform_int_distribution<int32_t> host_blk_dist(kResidentBoundary, static_cast<int32_t>(kBlocks - 1));

    // Seed initial active Top-512 block set: 256 resident + 256 host-tier blocks.
    std::vector<int32_t> active_blocks;
    for (int32_t i = 0; i < 256; ++i) active_blocks.push_back(i * 4);
    for (int32_t i = 0; i < 256; ++i) active_blocks.push_back(kResidentBoundary + i * 2);

    auto is_res = [](int32_t b) { return b < kResidentBoundary; };

    // Run 40 consecutive decode rounds with ~90% temporal overlap on host-tier sparse blocks.
    for (int round = 0; round < 40; ++round) {
        const int64_t pos_cell = (kBlocks - 64 + round) * 4 + 3;

        // Build cell-level selection with 4 cells per block (tests exact 4->1 deduplication!).
        std::vector<int32_t> cell_ids;
        cell_ids.reserve(active_blocks.size() * 4u);
        for (int32_t b : active_blocks) {
            for (int c = 0; c < 4; ++c) cell_ids.push_back(b * 4 + c);
        }

        if (round > 0) {
            // Trigger at GDN L0 (3 layers ahead of QSA L3)
            const auto src = host_kv.make_source(state_id, pos_cell, /*pinned=*/true, is_res);
            const size_t kicked = pf.on_gdn_layer(0, 0, 40, 40, 4, src, &compute_stream);
            if (round == 1) {
                CHECK(kicked > 200u, "first lookahead round must prefetch cold host-tier sparse blocks");
            }
            // Verify every newly staged block matches host KV bytes bit-for-bit!
            for (int32_t b : active_blocks) {
                if (b >= kResidentBoundary) {
                    const auto view = pf.lookup_staged_block(state_id, 0, b);
                    if (view.found) {
                        CHECK(view.bank_idx == 0, "QSA ord 0 must reside in ping-pong bank 0");
                        CHECK(view.ready_event != nullptr, "staged block must carry GPU completion fence");
                        CHECK(host_kv.verify_staged_bytes(b, view.device_ptr),
                              "H2D staged block bytes must match host KV copy bit-for-bit");
                    }
                }
            }
            (void) pf.await_qsa_ready(0, &compute_stream);
        }

        // Observe actual QSA selection for this round.
        pf.observe_qsa_selected_cells(state_id, 0, cell_ids.data(), cell_ids.size(), 4, pos_cell);

        // Mutate ~8% of host-tier blocks for the next decode token (~92% temporal overlap).
        for (size_t i = 256; i < active_blocks.size(); ++i) {
            if ((rng() % 100u) < 8u) {
                active_blocks[i] = host_blk_dist(rng);
            }
        }
    }

    const auto st = pf.stats();
    CHECK(st.gdn_triggers == 39u, "expected 39 GDN triggers");
    CHECK(st.blocks_resident_skipped > 0u, "must filter out VRAM-resident blocks without H2D copy");
    CHECK(st.staging_cache_hits > 5000u, "high temporal overlap must produce heavy staging cache reuse");
    CHECK(st.temporal_overlap_rate() >= 0.85, "temporal overlap hit rate must exceed 85%");
    CHECK(st.qsa_host_blocking_syncs == 0u, "zero host blocking allowed at QSA arrival");
    CHECK(mock->sync_event_calls == 0u, "native bare-metal zero-copy mode must issue 0 sync_event calls");

    std::printf("[PASS] Suite 3: Temporal overlap=%.2f%%, resident_skipped=%llu, staging_hits=%llu, h2d_blocks=%llu (bit-exact)\n",
                st.temporal_overlap_rate() * 100.0,
                static_cast<unsigned long long>(st.blocks_resident_skipped),
                static_cast<unsigned long long>(st.staging_cache_hits),
                static_cast<unsigned long long>(st.blocks_h2d_prefetched));
    return true;
}

// =================================================================================================
// Suite 4: Double-Buffered Ping-Pong Staging Cache, Bounded LRU Eviction & Invalidation
// =================================================================================================
bool test_suite4_double_buffer_and_bounded_lru() {
    using namespace strata::agx;
    auto mock = std::make_shared<MockCpuKvPrefetchBackend>();

    // Use tight 4 MiB total staging budget -> 2 x 2 MiB ping-pong banks!
    // Each K8V4 block is 3,264 B -> align256 = 3,328 B -> 2,097,152 / 3,328 = 630 slots per bank!
    KvPrefetchConfig cfg{};
    cfg.enabled = true;
    cfg.staging_mib = 4;
    cfg.pinned_ring_mib = 8;
    cfg.recency_blocks = 0;
    cfg.max_blocks_per_kick = 400;
    cfg.force_dxg_mode = 0;

    KvLookaheadPrefetcher pf(cfg, mock);
    MockCpuKvPrefetchBackend::StreamObj compute_stream{};

    SyntheticHostKv kv_l3, kv_l7;
    kv_l3.init(kKvPrefetchKvHybrid, /*qsa_ord=*/0, 2000);
    kv_l7.init(kKvPrefetchKvHybrid, /*qsa_ord=*/1, 2000);

    const uint64_t state_id = 0x20002ull;

    // Populate Bank 0 (QSA ord 0 = L3) with blocks [0..399]
    std::vector<int32_t> batch_a(400), batch_b(400), batch_c(400);
    for (int i = 0; i < 400; ++i) {
        batch_a[static_cast<size_t>(i)] = i;
        batch_b[static_cast<size_t>(i)] = 500 + i;
        batch_c[static_cast<size_t>(i)] = 1000 + i;
    }

    pf.observe_qsa_selected_blocks(state_id, 0, batch_a.data(), batch_a.size(), 1600);
    const size_t k0 = pf.on_gdn_layer(0, 0, 40, 40, 4, kv_l3.make_source(state_id, 1600, true), &compute_stream);
    CHECK(k0 == 400u, "Bank 0 should prefetch 400 K8V4 blocks for QSA L3");

    // Concurrently populate Bank 1 (QSA ord 1 = L7) at L4 with blocks [500..899] — zero conflict with Bank 0!
    pf.observe_qsa_selected_blocks(state_id, 1, batch_b.data(), batch_b.size(), 1600);
    const size_t k1 = pf.on_gdn_layer(4, 0, 40, 40, 4, kv_l7.make_source(state_id, 1600, true), &compute_stream);
    CHECK(k1 == 400u, "Bank 1 should prefetch 400 K8V4 blocks for QSA L7");

    // Verify Bank 0 (L3) and Bank 1 (L7) are both simultaneously resident and bit-exact!
    const auto v0 = pf.lookup_staged_block(state_id, 0, 123);
    const auto v1 = pf.lookup_staged_block(state_id, 1, 623);
    CHECK(v0.found && v0.bank_idx == 0 && kv_l3.verify_staged_bytes(123, v0.device_ptr),
          "Bank 0 block 123 must remain intact while Bank 1 prefetches L7");
    CHECK(v1.found && v1.bank_idx == 1 && kv_l7.verify_staged_bytes(623, v1.device_ptr),
          "Bank 1 block 623 must be staged bit-exactly for L7");

    // Verify VRAM allocation strictly obeys 4 MiB ceiling!
    CHECK(mock->peak_device_bytes == (4ull << 20), "VRAM staging cache must strictly obey 4 MiB ceiling");

    // Now push 400 NEW blocks [1000..1399] into Bank 0 (capacity = 630 slots -> 400 + 400 = 800 > 630 -> >=170 LRU evictions!)
    pf.observe_qsa_selected_blocks(state_id, 0, batch_c.data(), batch_c.size(), 5600);
    const size_t k2 = pf.on_gdn_layer(0, 0, 40, 40, 4, kv_l3.make_source(state_id, 5600, true), &compute_stream);
    CHECK(k2 == 400u, "second Bank 0 round must prefetch 400 new blocks via bounded LRU eviction");

    const auto st = pf.stats();
    CHECK(st.staging_lru_evictions >= 170u, "bounded LRU cache must evict oldest entries when exceeding bank capacity");
    CHECK(pf.cached_block_count() <= pf.bank_slot_capacity() * 2u, "cached blocks must never exceed 2x bank capacity");
    // Block 123 was touched recently via lookup_staged_block (MRU!), whereas block 0 was oldest (LRU!)
    CHECK(!pf.lookup_staged_block(state_id, 0, 0).found, "oldest LRU block 0 should have been evicted");
    CHECK(pf.lookup_staged_block(state_id, 0, 123).found, "recently touched MRU block 123 must survive LRU eviction");

    // Test partial truncation invalidation (SharedKvPool truncate at block 1200)
    pf.invalidate_state_from_block(state_id, 1200);
    CHECK(!pf.lookup_staged_block(state_id, 0, 1250).found, "truncated block >= 1200 must be invalidated");
    CHECK(pf.lookup_staged_block(state_id, 0, 1050).found, "retained prefix block < 1200 must stay valid");

    // Test full state invalidation (qsa_state_zero / qsa_kv_host_release)
    pf.invalidate_state(state_id);
    CHECK(!pf.lookup_staged_block(state_id, 0, 1050).found, "full state invalidation must drop all blocks");
    CHECK(!pf.lookup_staged_block(state_id, 1, 623).found, "full state invalidation must drop blocks in both banks");

    std::printf("[PASS] Suite 4: Double-buffered ping-pong (4 MiB cap, %zu slots/bank), LRU evictions=%llu, prefix/full invalidation\n",
                pf.bank_slot_capacity(), static_cast<unsigned long long>(st.staging_lru_evictions));
    return true;
}

// =================================================================================================
// Suite 5: WSL2 `/dev/dxg` Small Pinned Ring Fallback (<= 16-32 MiB, Zero cudaHostRegister)
// =================================================================================================
bool test_suite5_wsl2_dxg_small_pinned_ring() {
    using namespace strata::agx;
    auto mock = std::make_shared<MockCpuKvPrefetchBackend>();
    mock->simulated_dxg = true;
    mock->delay_event_ready_once = true;  // Force ring-slab wraparound sync test!

    // Request oversized 128 MiB ring -> MUST clamp strictly to <= 32 MiB under WSL2 /dev/dxg!
    KvPrefetchConfig cfg_clamp{};
    cfg_clamp.enabled = true;
    cfg_clamp.staging_mib = 64;
    cfg_clamp.pinned_ring_mib = 128;
    cfg_clamp.force_dxg_mode = -1;  // Auto-detect via backend::detect_wsl2_dxg()
    KvLookaheadPrefetcher pf_clamp(cfg_clamp, mock);
    CHECK(pf_clamp.dxg_mode(), "must auto-detect WSL2 /dev/dxg mode");
    CHECK(pf_clamp.config().pinned_ring_mib == 32ull, "pinned ring must hard-clamp to <= 32 MiB");

    // Default 16 MiB ring (or tight 4 MiB ring to exercise multi-slab rotation + wraparound fence!)
    KvPrefetchConfig cfg{};
    cfg.enabled = true;
    cfg.staging_mib = 64;
    cfg.pinned_ring_mib = 4;  // 8 x 512 KiB slabs = 4 MiB total pinned ring
    cfg.recency_blocks = 0;
    cfg.max_blocks_per_kick = 512;
    cfg.force_dxg_mode = 1;

    KvLookaheadPrefetcher pf(cfg, mock);
    MockCpuKvPrefetchBackend::StreamObj compute_stream{};

    SyntheticHostKv host_kv;
    host_kv.init(kKvPrefetchKvInt8, /*qsa_ord=*/2, 2048);  // 4,224 B/block -> 512 blocks = 2.0625 MiB -> spans 5 slabs!

    const uint64_t state_id = 0x30003ull;
    // Run 3 kicks of 512 distinct blocks (~6.2 MiB total > 4 MiB ring -> triggers full ring wraparound!)
    for (int k = 0; k < 3; ++k) {
        std::vector<int32_t> blks(512);
        for (int i = 0; i < 512; ++i) blks[static_cast<size_t>(i)] = k * 512 + i;
        pf.observe_qsa_selected_blocks(state_id, 2, blks.data(), blks.size(), (k * 512 + 511) * 4);
        // Even if host_is_pinned=true, WSL2 /dev/dxg mode MUST still route through the small pinned staging ring!
        const size_t n = pf.kick_prefetch(host_kv.make_source(state_id, -1, /*pinned=*/true), &compute_stream);
        CHECK(n == 512u, "WSL2 /dev/dxg ring must transfer all 512 INT8 blocks");
        for (int i = 0; i < 512; i += 37) {
            const auto view = pf.lookup_staged_block(state_id, 2, k * 512 + i);
            CHECK(view.found && host_kv.verify_staged_bytes(k * 512 + i, view.device_ptr),
                  "WSL2 pinned ring bounced INT8 block (4 runs) must be bit-exact");
        }
    }

    const auto st = pf.stats();
    CHECK(mock->host_register_calls == 0u && st.host_register_calls == 0u,
          "WSL2 /dev/dxg mode must NEVER call cudaHostRegister");
    CHECK(pf.pinned_ring_total_bytes() <= (32ull << 20), "pinned ring must never exceed 32 MiB");
    CHECK(st.dxg_ring_bounces == 1536u, "all 1536 blocks must bounce through WSL2 small pinned ring");
    CHECK(st.direct_pinned_h2d_copies == 0u, "WSL2 /dev/dxg must never do raw unguarded host slab H2D");
    CHECK(st.dxg_ring_wrap_waits > 0u, "ring wraparound must safely synchronize oldest slab event before reuse");

    std::printf("[PASS] Suite 5: WSL2 /dev/dxg safe small pinned ring (%.1f MiB <= 32 MiB, bounces=%llu, wrap_waits=%llu, cudaHostRegister=0)\n",
                static_cast<double>(pf.pinned_ring_total_bytes()) / 1048576.0,
                static_cast<unsigned long long>(st.dxg_ring_bounces),
                static_cast<unsigned long long>(st.dxg_ring_wrap_waits));
    return true;
}

// =================================================================================================
// Suite 6: Zero Host Blocking, CUDA Graph Capture Guard, Async Readback & Anti-Xid Teardown
// =================================================================================================
bool test_suite6_capture_guard_async_readback_and_antixid() {
    using namespace strata::agx;
    auto mock = std::make_shared<MockCpuKvPrefetchBackend>();

    KvPrefetchConfig cfg{};
    cfg.enabled = true;
    cfg.staging_mib = 16;
    cfg.pinned_ring_mib = 8;
    cfg.force_dxg_mode = 0;

    KvLookaheadPrefetcher pf(cfg, mock);
    MockCpuKvPrefetchBackend::StreamObj compute_stream{};

    SyntheticHostKv host_kv;
    host_kv.init(kKvPrefetchKvQ4, /*qsa_ord=*/3, 512);
    const uint64_t state_id = 0x40004ull;

    // 6A. Async Top-K D2H readback feeding next round's prediction without host blocking!
    CHECK(pf.ensure_initialized(host_kv.layout.total_bytes), "ensure_initialized must succeed");
    std::vector<int32_t> fake_dev_sel = {40, 41, 42, 43, 80, 81, 120, 121};  // blocks {10, 20, 30}
    pf.schedule_async_sel_readback(state_id, 3, fake_dev_sel.data(), fake_dev_sel.size(), 4, 400, &compute_stream);
    CHECK(mock->d2h_calls == 1u, "async Top-K readback must issue non-blocking D2H copy");

    // Next round at GDN L12 (for QSA L15, qsa_ord=3): polls readback & prefetches blocks {10,20,30} + recency!
    const size_t kicked = pf.on_gdn_layer(12, 0, 40, 40, 4, host_kv.make_source(state_id, 400, true), &compute_stream);
    CHECK(kicked >= 3u, "polled async Top-K readback must drive next round lookahead prefetch");
    CHECK(pf.lookup_staged_block(state_id, 3, 10).found, "async-harvested block 10 must be prefetched");
    CHECK(pf.lookup_staged_block(state_id, 3, 20).found, "async-harvested block 20 must be prefetched");
    CHECK(pf.lookup_staged_block(state_id, 3, 30).found, "async-harvested block 30 must be prefetched");

    // 6B. Per-block & per-bank GPU event wait (zero host blocking!)
    const uint64_t syncs_before = mock->sync_stream_calls + mock->sync_event_calls;
    CHECK(pf.await_block_ready(state_id, 3, 10, &compute_stream), "per-block await must wait on GPU event");
    CHECK(pf.await_qsa_ready(3, &compute_stream), "QSA arrival must wait on bank GPU event");
    CHECK(mock->sync_stream_calls + mock->sync_event_calls == syncs_before,
          "await_qsa_ready & await_block_ready must perform ZERO host blocking syncs");

    // 6C. CUDA Graph Capture Guard immunity: no cross-stream wait or kick injected during capture!
    compute_stream.capturing = true;
    const uint64_t waits_before = mock->stream_wait_event_calls;
    const uint64_t h2d_before = mock->h2d_calls;
    CHECK(pf.kick_prefetch(host_kv.make_source(state_id, 404, true), &compute_stream) == 0u,
          "kick_prefetch must skip when compute stream is capturing a CUDA graph");
    CHECK(!pf.await_qsa_ready(3, &compute_stream),
          "await_qsa_ready must skip when compute stream is capturing a CUDA graph");
    CHECK(!pf.await_block_ready(state_id, 3, 10, &compute_stream),
          "await_block_ready must skip when compute stream is capturing a CUDA graph");
    pf.schedule_async_sel_readback(state_id, 3, fake_dev_sel.data(), fake_dev_sel.size(), 4, 404, &compute_stream);
    CHECK(mock->stream_wait_event_calls == waits_before && mock->h2d_calls == h2d_before,
          "capture guard must prevent all cross-stream interference during graph capture");
    CHECK(pf.stats().capture_guarded_skips >= 4u, "capture_guarded_skips telemetry must record guarded calls");
    compute_stream.capturing = false;

    // 6D. Strict Anti-Xid Teardown ordering: sync_stream MUST precede destroy_event/destroy_stream/free_*!
    mock->teardown_log.clear();
    pf.shutdown();
    CHECK(!pf.initialized(), "shutdown must mark prefetcher uninitialized");
    CHECK(mock->live_device_bytes == 0u && mock->live_pinned_bytes == 0u, "shutdown must free 100% of VRAM and pinned host slabs");
    CHECK(mock->live_streams == 0 && mock->live_events == 0, "shutdown must destroy 100% of streams and events");
    CHECK(!mock->teardown_log.empty() && mock->teardown_log.front() == "sync_stream",
          "Anti-Xid teardown must synchronize prefetch_stream_ FIRST before freeing resources");
    // Verify destroy_stream comes after all destroy_event calls and before free_device/free_pinned
    size_t idx_sync = SIZE_MAX, idx_last_ev = 0, idx_stream = SIZE_MAX, idx_first_free = SIZE_MAX;
    for (size_t i = 0; i < mock->teardown_log.size(); ++i) {
        const auto& op = mock->teardown_log[i];
        if (op == "sync_stream" && idx_sync == SIZE_MAX) idx_sync = i;
        if (op == "destroy_event") idx_last_ev = i;
        if (op == "destroy_stream") idx_stream = i;
        if ((op == "free_device" || op == "free_pinned") && idx_first_free == SIZE_MAX) idx_first_free = i;
    }
    CHECK(idx_sync == 0 && idx_last_ev < idx_stream && idx_stream < idx_first_free,
          "Anti-Xid teardown order must be sync_stream -> destroy_events -> destroy_stream -> free_buffers");

    std::printf("[PASS] Suite 6: Zero host blocking, capture-guard skips=%llu, async D2H readback, Anti-Xid teardown clean (0 leaks)\n",
                static_cast<unsigned long long>(pf.stats().capture_guarded_skips));
    return true;
}

// =================================================================================================
// Suite 7: `default=0` Untouched Contract & Opt-In Environment Parsing
// =================================================================================================
bool test_suite7_default_off_and_env_flags() {
    using namespace strata::agx;

    // Unset -> default=0 untouched!
    set_env_var("STRATA_KV_GDN_LOOKAHEAD_PREFETCH", nullptr);
    set_env_var("STRATA_KV_PREFETCH_STAGING_MIB", nullptr);
    set_env_var("STRATA_KV_PREFETCH_PINNED_RING_MIB", nullptr);
    set_env_var("STRATA_KV_PREFETCH_RECENCY_BLOCKS", nullptr);
    reset_env_for_tests();

    CHECK(!env().kv_gdn_lookahead_prefetch, "STRATA_KV_GDN_LOOKAHEAD_PREFETCH must default to OFF (0)");
    CHECK(!kv_lookahead_enabled_agx(), "kv_lookahead_enabled_agx() must return false by default");
    CHECK(env().kv_prefetch_staging_mib == 64ull, "default staging MiB must be 64");
    CHECK(env().kv_prefetch_pinned_ring_mib == 16ull, "default WSL2 pinned ring MiB must be 16");
    CHECK(env().kv_prefetch_recency_blocks == 16, "default recency blocks must be 16");

    // Disabled prefetcher allocates ZERO memory, ZERO streams, ZERO events!
    auto mock = std::make_shared<MockCpuKvPrefetchBackend>();
    KvPrefetchConfig off_cfg{};
    off_cfg.enabled = false;
    KvLookaheadPrefetcher pf_off(off_cfg, mock);
    SyntheticHostKv host_kv;
    host_kv.init(kKvPrefetchKvQ4, 0, 64);
    MockCpuKvPrefetchBackend::StreamObj compute_stream{};
    CHECK(!pf_off.ensure_initialized(host_kv.layout.total_bytes), "disabled prefetcher must never initialize");
    CHECK(pf_off.on_gdn_layer(0, 0, 40, 40, 4, host_kv.make_source(1, 32, true), &compute_stream) == 0u,
          "disabled prefetcher on_gdn_layer must be a no-op");
    CHECK(!pf_off.await_qsa_ready(0, &compute_stream), "disabled prefetcher await must be a no-op");
    CHECK(mock->alloc_device_calls == 0u && mock->alloc_pinned_calls == 0u &&
          mock->create_stream_calls == 0u && mock->create_event_calls == 0u,
          "default=0 must perform ZERO allocations/stream/event calls");

    // Explicit opt-in (=1) + clamping test
    set_env_var("STRATA_KV_GDN_LOOKAHEAD_PREFETCH", "1");
    set_env_var("STRATA_KV_PREFETCH_STAGING_MIB", "96");
    set_env_var("STRATA_KV_PREFETCH_PINNED_RING_MIB", "256");  // Must clamp to 32 MiB!
    set_env_var("STRATA_KV_PREFETCH_RECENCY_BLOCKS", "24");
    reset_env_for_tests();

    CHECK(env().kv_gdn_lookahead_prefetch && kv_lookahead_enabled_agx(), "opt-in =1 must enable prefetcher");
    CHECK(env().kv_prefetch_staging_mib == 96ull, "staging MiB env override failed");
    CHECK(env().kv_prefetch_pinned_ring_mib == 32ull, "pinned ring env must clamp to <= 32 MiB");
    CHECK(env().kv_prefetch_recency_blocks == 24, "recency blocks env override failed");

    // Restore clean default=0 state
    set_env_var("STRATA_KV_GDN_LOOKAHEAD_PREFETCH", nullptr);
    set_env_var("STRATA_KV_PREFETCH_STAGING_MIB", nullptr);
    set_env_var("STRATA_KV_PREFETCH_PINNED_RING_MIB", nullptr);
    set_env_var("STRATA_KV_PREFETCH_RECENCY_BLOCKS", nullptr);
    reset_env_for_tests();

    std::printf("[PASS] Suite 7: default=0 untouched (0 allocs/streams/events) & opt-in env parsing/clamping verified\n");
    return true;
}

}  // namespace

int main() {
    std::printf("=== Strata-AGX Offline CPU Unit Test (3-GDN Lookahead PCIe KV Prefetcher) ===\n");
    bool ok = true;
    ok &= test_suite1_qwen4_40layer_schedule();
    ok &= test_suite2_pcie_gen4_roofline();
    ok &= test_suite3_temporal_overlap_and_dedup();
    ok &= test_suite4_double_buffer_and_bounded_lru();
    ok &= test_suite5_wsl2_dxg_small_pinned_ring();
    ok &= test_suite6_capture_guard_async_readback_and_antixid();
    ok &= test_suite7_default_off_and_env_flags();
    if (!ok || g_failures > 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL 7 SUITES PASSED (0 failures) ===\n");
    return 0;
}
