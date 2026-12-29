// src/agx/tests/agx_prefill_graph_capture_test.cpp - Offline CPU unit test suite for CUDA-Graph fixed micro-chunk prefill.
//
// Zero live GPU execution required (runs with CUDA_VISIBLE_DEVICES="").
// Verifies:
//   1. PrefillChunkDesc 64-byte POD contract & GPU/CPU QSA step-record formula parity.
//   2. Key canonicalization (stage_id, chunk_T, kv_mode, lora_epoch, has_handoff, segment_id, arena_fp).
//   3. Shape eligibility (512 / 1024 / 2048 eligible vs odd tail < 512, 777, 1536, 4096 fail-closed).
//   4. Warmup-first capture protocol, captured segment_flags preservation/restoration, and replay hits.
//   5. LoRA epoch invalidation on weight/scale swap + fail-closed fallback on active swap / runtime delta.
//   6. LRU eviction order (MRU promotion on hit, true LRU victim evicted strictly outside capture).
//   7. Sticky capture-error fail-closed fallback & Anti-Xid deferred destroy queue while capturing.
//   8. Default=0 (STRATA_PF_CUDA_GRAPH unset / 0) untouched eager passthrough behavior.
//   9. 40-layer Qwen4 segment partition & launch-reduction physics verification.

#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_graph_capture.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
static void set_env_var(const char* k, const char* v) { _putenv_s(k, v ? v : ""); }
#else
static void set_env_var(const char* k, const char* v) {
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
}
#endif

namespace {

using namespace strata::agx;

int g_fail_count = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                \
            ++g_fail_count;                                                                        \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

struct MockGraphBackend {
    bool stream_capturing = false;
    bool fail_begin_capture = false;
    bool fail_end_instantiate = false;
    bool return_zero_nodes = false;
    bool fail_launch = false;
    bool destroy_called_during_capture = false;
    int begin_calls = 0;
    int end_calls = 0;
    int abort_calls = 0;
    int launch_calls = 0;
    int destroy_calls = 0;
    int trim_calls = 0;
    size_t mock_graph_used_bytes = 0;
    size_t mock_free_vram_bytes = 1200ull << 20;
    size_t mock_bytes_per_exec = 2ull << 20;
    uintptr_t next_handle = 0x1000u;
    std::vector<uintptr_t> destroyed_handles;
    std::vector<uintptr_t> launched_handles;

    PrefillGraphBackendOps ops() noexcept {
        PrefillGraphBackendOps o{};
        o.ctx = this;
        o.is_stream_capturing = [](void* ctx, void* /*stream*/) noexcept -> bool {
            return static_cast<MockGraphBackend*>(ctx)->stream_capturing;
        };
        o.begin_capture = [](void* ctx, int /*dev*/, void* /*stream*/, std::string& err) noexcept -> bool {
            auto* m = static_cast<MockGraphBackend*>(ctx);
            ++m->begin_calls;
            if (m->fail_begin_capture) {
                err = "mock: begin_capture failed";
                return false;
            }
            m->stream_capturing = true;
            return true;
        };
        o.end_and_instantiate = [](void* ctx, int /*dev*/, void* /*stream*/, void** out_exec,
                                   size_t* out_nodes, std::string& err) noexcept -> bool {
            auto* m = static_cast<MockGraphBackend*>(ctx);
            ++m->end_calls;
            m->stream_capturing = false;
            if (m->fail_end_instantiate) {
                err = "mock: instantiate failed";
                *out_exec = nullptr;
                if (out_nodes) *out_nodes = 0;
                return false;
            }
            if (m->return_zero_nodes) {
                *out_exec = nullptr;
                if (out_nodes) *out_nodes = 0;
                err = "mock: zero nodes";
                return false;
            }
            const uintptr_t h = m->next_handle++;
            *out_exec = reinterpret_cast<void*>(h);
            if (out_nodes) *out_nodes = 12;
            return true;
        };
        o.abort_capture = [](void* ctx, int /*dev*/, void* /*stream*/) noexcept {
            auto* m = static_cast<MockGraphBackend*>(ctx);
            ++m->abort_calls;
            m->stream_capturing = false;
        };
        o.launch_exec = [](void* ctx, int /*dev*/, void* exec, void* /*stream*/, std::string& err) noexcept -> bool {
            auto* m = static_cast<MockGraphBackend*>(ctx);
            ++m->launch_calls;
            if (m->fail_launch) {
                err = "mock: launch failed";
                return false;
            }
            m->launched_handles.push_back(reinterpret_cast<uintptr_t>(exec));
            return true;
        };
        o.sync_and_destroy_exec = [](void* ctx, int /*dev*/, void* /*stream*/, void* exec) noexcept {
            auto* m = static_cast<MockGraphBackend*>(ctx);
            if (m->stream_capturing) m->destroy_called_during_capture = true;
            ++m->destroy_calls;
            if (m->mock_graph_used_bytes >= m->mock_bytes_per_exec) {
                m->mock_graph_used_bytes -= m->mock_bytes_per_exec;
            } else {
                m->mock_graph_used_bytes = 0;
            }
            m->destroyed_handles.push_back(reinterpret_cast<uintptr_t>(exec));
        };
        o.query_vram_usage = [](void* ctx, int /*dev*/, size_t* used, size_t* free_b) noexcept -> bool {
            auto* m = static_cast<MockGraphBackend*>(ctx);
            *used = m->mock_graph_used_bytes;
            *free_b = m->mock_free_vram_bytes;
            return true;
        };
        o.trim_graph_mem = [](void* ctx, int /*dev*/) noexcept {
            auto* m = static_cast<MockGraphBackend*>(ctx);
            ++m->trim_calls;
        };
        return o;
    }
};

PrefillGraphKey make_key(int32_t stage, int32_t T, int32_t kv, uint64_t ep, bool handoff, uint32_t seg = 0u) {
    PrefillGraphKey k{};
    k.stage_id    = stage;
    k.chunk_T     = T;
    k.kv_mode     = kv;
    k.lora_epoch  = ep;
    k.has_handoff = handoff;
    k.segment_id  = seg;
    k.arena_fp    = 0xABCDEF0123456789ull;
    return k;
}

PrefillGraphEligibilityInput make_elig(int32_t stage, int64_t T, int32_t kv = 0) {
    PrefillGraphEligibilityInput e{};
    e.enabled  = true;
    e.stage_id = stage;
    e.chunk_T  = T;
    e.kv_mode  = kv;
    return e;
}

bool test_suite_1_desc_pod_and_qsa_step_parity() {
    CHECK(sizeof(PrefillChunkDesc) == 64, "PrefillChunkDesc exact 64B cacheline size");
    CHECK(alignof(PrefillChunkDesc) == 64, "PrefillChunkDesc exact 64B alignment");

    // Verify QSA step-record formula parity across edge positions (including exact 2048/2051 boundary).
    const int64_t positions[] = {0, 1, 2, 3, 4, 511, 512, 2047, 2048, 2050, 2051, 2052, 16384, 131072, 262143};
    constexpr int32_t kBlk = 4;
    constexpr int32_t kTopK = 2048;
    for (int64_t pos : positions) {
        int32_t st[4] = {};
        prefill_graph_fill_step_cpu(st, pos, kBlk, kTopK);
        const int64_t n_kv = pos + 1;
        const int64_t exp_nbid = n_kv / kBlk;
        const int64_t exp_w = (n_kv < (kTopK + kBlk - 1)) ? n_kv : (kTopK + kBlk - 1);
        CHECK(st[0] == static_cast<int32_t>(pos), "step[0] == pos");
        CHECK(st[1] == static_cast<int32_t>(n_kv), "step[1] == pos + 1");
        CHECK(st[2] == static_cast<int32_t>(exp_nbid), "step[2] == n_kv / idx_block");
        CHECK(st[3] == static_cast<int32_t>(exp_w), "step[3] == min(n_kv, top_k + r - 1)");
    }

    // Verify segment_id encoding uniqueness across layers & segment kinds.
    const uint32_t id_gdn_l0 = make_prefill_segment_id(0, PrefillSegmentKind::kGdnAttention);
    const uint32_t id_gdn_l1 = make_prefill_segment_id(1, PrefillSegmentKind::kGdnAttention);
    const uint32_t id_qsa_l3 = make_prefill_segment_id(3, PrefillSegmentKind::kQsaProjections);
    const uint32_t id_moe_l0 = make_prefill_segment_id(0, PrefillSegmentKind::kMoeFusedFull);
    CHECK(id_gdn_l0 != id_gdn_l1, "distinct layers yield distinct segment_ids");
    CHECK(id_gdn_l0 != id_moe_l0, "distinct kinds on same layer yield distinct segment_ids");
    CHECK(id_qsa_l3 != id_gdn_l1, "QSA and GDN segment_ids distinct");

    // Verify arena pointer fingerprint changes on any pointer move (relayout / set_session safety).
    const uint64_t fp0 = prefill_graph_compute_arena_fp(
        reinterpret_cast<const void*>(0x10000), reinterpret_cast<const void*>(0x20000),
        reinterpret_cast<const void*>(0x30000), reinterpret_cast<const void*>(0x40000));
    const uint64_t fp1 = prefill_graph_compute_arena_fp(
        reinterpret_cast<const void*>(0x10000), reinterpret_cast<const void*>(0x28000),
        reinterpret_cast<const void*>(0x30000), reinterpret_cast<const void*>(0x40000));
    CHECK(fp0 != fp1, "gdn_state_ptr change alters arena_fp");

    std::printf("[Suite 1: PrefillChunkDesc POD & QSA Step Parity] -> PASS\n");
    return true;
}

bool test_suite_2_key_canonicalization() {
    PrefillGraphKey c0{}, c1{};
    // When lora_loaded == false, arbitrary lora_epoch canonicalizes to 0!
    CHECK(canonicalize_prefill_graph_key(make_key(0, 2048, 0, 99ull, true, 7u), /*lora_loaded=*/false, c0),
          "canonicalize valid key without LoRA");
    CHECK(canonicalize_prefill_graph_key(make_key(0, 2048, 0, 1ull, true, 7u), /*lora_loaded=*/false, c1),
          "canonicalize equivalent key without LoRA");
    CHECK(c0.lora_epoch == 0ull && c1.lora_epoch == 0ull, "no-LoRA canonical epoch == 0");
    CHECK(c0 == c1, "canonicalized keys compare equal");
    CHECK(PrefillGraphKeyHash{}(c0) == PrefillGraphKeyHash{}(c1), "canonicalized keys hash equal");

    // When lora_loaded == true, lora_epoch is preserved and distinguishes epochs.
    PrefillGraphKey l1{}, l2{};
    CHECK(canonicalize_prefill_graph_key(make_key(1, 1024, 2, 5ull, false, 3u), /*lora_loaded=*/true, l1),
          "canonicalize valid key with LoRA epoch 5");
    CHECK(canonicalize_prefill_graph_key(make_key(1, 1024, 2, 6ull, false, 3u), /*lora_loaded=*/true, l2),
          "canonicalize valid key with LoRA epoch 6");
    CHECK(l1.lora_epoch == 5ull && l2.lora_epoch == 6ull, "LoRA epoch preserved");
    CHECK(l1 != l2, "different LoRA epochs compare unequal");

    // Every canonical key field distinguishes keys.
    PrefillGraphKey base{}, diff{};
    CHECK(canonicalize_prefill_graph_key(make_key(0, 1024, 0, 2ull, false, 1u), true, base), "base key");
    CHECK(canonicalize_prefill_graph_key(make_key(1, 1024, 0, 2ull, false, 1u), true, diff) && base != diff, "stage_id differs");
    CHECK(canonicalize_prefill_graph_key(make_key(0, 2048, 0, 2ull, false, 1u), true, diff) && base != diff, "chunk_T differs");
    CHECK(canonicalize_prefill_graph_key(make_key(0, 1024, 1, 2ull, false, 1u), true, diff) && base != diff, "kv_mode differs");
    CHECK(canonicalize_prefill_graph_key(make_key(0, 1024, 0, 2ull, true,  1u), true, diff) && base != diff, "has_handoff differs");

    // Invalid keys rejected cleanly.
    CHECK(!canonicalize_prefill_graph_key(make_key(-1, 1024, 0, 1ull, false), true, diff), "negative stage rejected");
    CHECK(!canonicalize_prefill_graph_key(make_key(0, 384, 0, 1ull, false), true, diff), "tail T=384 rejected");
    CHECK(!canonicalize_prefill_graph_key(make_key(0, 1536, 0, 1ull, false), true, diff), "non-canonical T=1536 rejected");
    CHECK(!canonicalize_prefill_graph_key(make_key(0, 4096, 0, 1ull, false), true, diff), "oversized T=4096 rejected");
    CHECK(!canonicalize_prefill_graph_key(make_key(0, 1024, 3, 1ull, false), true, diff), "unknown kv_mode=3 rejected");

    std::printf("[Suite 2: Key Canonicalization] -> PASS\n");
    return true;
}

bool test_suite_3_shape_and_feature_eligibility() {
    // Eligible canonical shapes: 512, 1024, 2048.
    for (int64_t T : {512ll, 1024ll, 2048ll}) {
        CHECK(is_prefill_graph_eligible_t(T), "canonical T eligible");
        CHECK(check_prefill_graph_eligibility(make_elig(0, T)) == PrefillGraphEligibility::kEligible,
              "canonical T passes eligibility gate");
    }

    // Variable tails (< 512) and non-canonical shapes MUST fail closed.
    for (int64_t T : {-1ll, 0ll, 1ll, 17ll, 64ll, 128ll, 255ll, 256ll, 511ll, 513ll, 768ll, 1000ll, 1536ll, 2047ll, 3072ll, 4096ll}) {
        CHECK(!is_prefill_graph_eligible_t(T), "non-canonical/tail T ineligible");
        CHECK(check_prefill_graph_eligibility(make_elig(0, T)) == PrefillGraphEligibility::kUnsupportedShape,
              "non-canonical/tail T returns kUnsupportedShape");
    }

    // Feature blockers fail closed with exact diagnostic reasons.
    {
        auto e = make_elig(0, 2048); e.enabled = false;
        CHECK(check_prefill_graph_eligibility(e) == PrefillGraphEligibility::kDisabled, "disabled gate");
    }
    {
        auto e = make_elig(0, 2048); e.lora_swap_active = true;
        CHECK(check_prefill_graph_eligibility(e) == PrefillGraphEligibility::kActiveLoraSwap, "active LoRA swap gate");
    }
    {
        auto e = make_elig(0, 2048); e.lora_needs_runtime_delta = true;
        CHECK(check_prefill_graph_eligibility(e) == PrefillGraphEligibility::kLoraRuntimeDelta, "LoRA runtime delta gate");
    }
    {
        auto e = make_elig(0, 512); e.has_dynamic_moe = true;
        CHECK(check_prefill_graph_eligibility(e) == PrefillGraphEligibility::kDynamicMoeRoute, "dynamic MoE split gate");
    }
    {
        auto e = make_elig(0, 2048); e.has_qsa_pos_baked_ops = true;
        CHECK(check_prefill_graph_eligibility(e) == PrefillGraphEligibility::kQsaPositionBaked, "QSA pos-baked split gate");
    }
    {
        auto e = make_elig(0, 2048); e.has_ple_block = true;
        CHECK(check_prefill_graph_eligibility(e) == PrefillGraphEligibility::kPleHostSync, "PLE host sync gate");
    }
    {
        auto e = make_elig(0, 2048); e.has_unsupported_feature = true;
        CHECK(check_prefill_graph_eligibility(e) == PrefillGraphEligibility::kUnsupportedFeature, "unsupported feature gate");
    }

    std::printf("[Suite 3: Shape Eligibility (512/1024/2048 vs Odd Tail Fail-Closed)] -> PASS\n");
    return true;
}

bool test_suite_4_warmup_capture_replay_and_flags() {
    MockGraphBackend mock{};
    PrefillGraphCacheConfig cfg{};
    cfg.max_entries = 8;
    cfg.warmup_hits_before_capture = 1;
    PrefillGraphCache cache(/*device=*/0, cfg, mock.ops());

    void* const fake_stream = reinterpret_cast<void*>(0xCAFEu);
    const auto key = make_key(0, 2048, 0, 1ull, false, make_prefill_segment_id(4, PrefillSegmentKind::kMoeFusedFull));
    const auto elig = make_elig(0, 2048, 0);

    int body_runs = 0;
    uint32_t flags = 0u;
    bool replayed = false;
    std::string err;

    // Call 1: warmup eager execution (NO capture yet).
    auto body = [&]() -> bool {
        ++body_runs;
        flags = 0x1u;  // simulates dm16_used = true set inside body
        return true;
    };
    CHECK(cache.execute_or_capture(key, true, elig, fake_stream, body, flags, replayed, err), "warmup call succeeds");
    CHECK(body_runs == 1 && !replayed && flags == 0x1u, "warmup executed body eagerly");
    CHECK(cache.stats().warmups == 1 && cache.stats().captures == 0 && mock.begin_calls == 0, "no capture on warmup");

    // Call 2: capture + instantiate + launch.
    flags = 0u;
    CHECK(cache.execute_or_capture(key, true, elig, fake_stream, body, flags, replayed, err), "capture call succeeds");
    CHECK(body_runs == 2 && !replayed && flags == 0x1u, "capture ran body once during recording");
    CHECK(cache.stats().captures == 1 && mock.begin_calls == 1 && mock.end_calls == 1 && mock.launch_calls == 1,
          "captured and launched graph");

    // Call 3: cache hit -> body NOT re-executed, captured flags (0x1u) restored automatically!
    flags = 0u;
    CHECK(cache.execute_or_capture(key, true, elig, fake_stream, body, flags, replayed, err), "replay hit succeeds");
    CHECK(body_runs == 2 && replayed && flags == 0x1u, "replay skipped body and restored dm16_used flag");
    CHECK(cache.stats().hits == 1 && mock.launch_calls == 2, "hit counter and launch count incremented");

    // Odd tail chunk (T=311) fails closed directly to eager without polluting cache!
    const auto tail_key = make_key(0, 311, 0, 1ull, false, make_prefill_segment_id(4, PrefillSegmentKind::kMoeFusedFull));
    const auto tail_elig = make_elig(0, 311, 0);
    flags = 0u;
    CHECK(cache.execute_or_capture(tail_key, true, tail_elig, fake_stream, body, flags, replayed, err),
          "tail chunk fails closed cleanly to eager");
    CHECK(body_runs == 3 && !replayed && cache.size() == 1 && cache.stats().eager_fallbacks == 1,
          "tail ran eager and did not enter cache");

    std::printf("[Suite 4: Warmup-First Capture, Replay & Captured-Flag Parity] -> PASS\n");
    return true;
}

bool test_suite_5_lora_epoch_invalidation_and_active_swap_guard() {
    MockGraphBackend mock{};
    PrefillGraphCacheConfig cfg{};
    cfg.max_entries = 8;
    cfg.warmup_hits_before_capture = 0;  // capture immediately on miss for deterministic epoch test
    PrefillGraphCache cache(0, cfg, mock.ops());
    void* const fake_stream = reinterpret_cast<void*>(0xBEEFu);

    int body_runs = 0;
    auto body = [&]() -> bool { ++body_runs; return true; };
    uint32_t flags = 0;
    bool replayed = false;
    std::string err;

    const auto k_ep1_a = make_key(0, 2048, 0, 10ull, false, make_prefill_segment_id(0, PrefillSegmentKind::kGdnAttention));
    const auto k_ep1_b = make_key(0, 1024, 0, 10ull, true,  make_prefill_segment_id(2, PrefillSegmentKind::kGdnAttention));
    CHECK(cache.execute_or_capture(k_ep1_a, true, make_elig(0, 2048), fake_stream, body, flags, replayed, err), "capture ep10 a");
    CHECK(cache.execute_or_capture(k_ep1_b, true, make_elig(0, 1024), fake_stream, body, flags, replayed, err), "capture ep10 b");
    CHECK(cache.size() == 2 && cache.active_lora_epoch() == 10ull, "2 graphs live at epoch 10");

    // Active LoRA swap fails closed to eager (does NOT launch stale graph or capture mid-swap).
    auto elig_swap = make_elig(0, 2048);
    elig_swap.lora_swap_active = true;
    CHECK(cache.execute_or_capture(k_ep1_a, true, elig_swap, fake_stream, body, flags, replayed, err),
          "active swap runs eager");
    CHECK(!replayed && cache.stats().eager_fallbacks == 1, "active swap bypassed graph replay");

    // Vision turn completes swap -> epoch advances 10 -> 11! Both epoch-10 graphs MUST be purged!
    const auto k_ep2_a = make_key(0, 2048, 0, 11ull, false, make_prefill_segment_id(0, PrefillSegmentKind::kGdnAttention));
    CHECK(cache.execute_or_capture(k_ep2_a, true, make_elig(0, 2048), fake_stream, body, flags, replayed, err),
          "epoch 11 triggers invalidation + fresh capture");
    CHECK(!replayed, "epoch 11 did not reuse epoch 10 graph");
    CHECK(cache.stats().epoch_invalidations == 2, "both stale epoch-10 graphs invalidated");
    CHECK(mock.destroy_calls == 2 && !mock.destroy_called_during_capture,
          "both stale execs destroyed cleanly outside capture");
    CHECK(cache.size() == 1 && !cache.contains(k_ep1_a) && !cache.contains(k_ep1_b) && cache.contains(k_ep2_a),
          "only epoch 11 graph remains cached");

    // Next call at epoch 11 hits!
    CHECK(cache.execute_or_capture(k_ep2_a, true, make_elig(0, 2048), fake_stream, body, flags, replayed, err),
          "epoch 11 second call hits");
    CHECK(replayed && cache.stats().hits == 1, "epoch 11 replay hit");

    std::printf("[Suite 5: LoRA Epoch Invalidation & Active Swap Fail-Closed] -> PASS\n");
    return true;
}

bool test_suite_6_lru_eviction_order() {
    MockGraphBackend mock{};
    PrefillGraphCacheConfig cfg{};
    cfg.max_entries = 3;
    cfg.warmup_hits_before_capture = 0;
    PrefillGraphCache cache(0, cfg, mock.ops());
    void* const fake_stream = reinterpret_cast<void*>(0x1234u);

    auto body = []() -> bool { return true; };
    uint32_t flags = 0;
    bool replayed = false;
    std::string err;

    const auto kA = make_key(0, 2048, 0, 1ull, false, 1u);
    const auto kB = make_key(0, 1024, 0, 1ull, false, 2u);
    const auto kC = make_key(0, 512,  0, 1ull, false, 3u);
    const auto kD = make_key(1, 2048, 0, 1ull, true,  4u);

    // Insert A, B, C -> MRU..LRU is [C, B, A] (descending T avoids anti-UAF growth purge).
    CHECK(cache.execute_or_capture(kA, true, make_elig(0, 2048), fake_stream, body, flags, replayed, err), "insert A");
    CHECK(cache.execute_or_capture(kB, true, make_elig(0, 1024), fake_stream, body, flags, replayed, err), "insert B");
    CHECK(cache.execute_or_capture(kC, true, make_elig(0, 512),  fake_stream, body, flags, replayed, err), "insert C");
    {
        const auto ord = cache.lru_keys_snapshot();
        CHECK(ord.size() == 3 && ord[0] == kC && ord[1] == kB && ord[2] == kA, "order [C, B, A]");
    }

    // Touch A -> promotes A to MRU -> order becomes [A, C, B] (B is now LRU!).
    CHECK(cache.execute_or_capture(kA, true, make_elig(0, 2048), fake_stream, body, flags, replayed, err), "hit A");
    CHECK(replayed, "A was cache hit");
    {
        const auto ord = cache.lru_keys_snapshot();
        CHECK(ord.size() == 3 && ord[0] == kA && ord[1] == kC && ord[2] == kB, "order promoted to [A, C, B]");
    }

    // Insert D -> MUST evict B (handle 0x1001), leaving [D, A, C]!
    CHECK(cache.execute_or_capture(kD, true, make_elig(1, 2048), fake_stream, body, flags, replayed, err), "insert D");
    CHECK(!replayed && cache.stats().evictions == 1 && mock.destroy_calls == 1, "exactly 1 LRU eviction");
    CHECK(!mock.destroy_called_during_capture, "eviction destroyed strictly outside capture");
    CHECK(mock.destroyed_handles.size() == 1 && mock.destroyed_handles[0] == 0x1001u,
          "evicted exact LRU victim B (handle 0x1001)");
    {
        const auto ord = cache.lru_keys_snapshot();
        CHECK(ord.size() == 3 && ord[0] == kD && ord[1] == kA && ord[2] == kC, "post-evict order [D, A, C]");
        CHECK(!cache.contains(kB), "B evicted from cache");
    }

    std::printf("[Suite 6: LRU Eviction Order & Anti-Xid Eviction Safety] -> PASS\n");
    return true;
}

bool test_suite_7_capture_error_fallback_and_anti_xid_deferred_destroy() {
    MockGraphBackend mock{};
    PrefillGraphCacheConfig cfg{};
    cfg.max_entries = 4;
    cfg.warmup_hits_before_capture = 0;
    PrefillGraphCache cache(0, cfg, mock.ops());
    void* const fake_stream = reinterpret_cast<void*>(0x5678u);

    int body_runs = 0;
    auto body = [&]() -> bool { ++body_runs; return true; };
    uint32_t flags = 0;
    bool replayed = false;
    std::string err;

    // Simulate capture instantiation error -> MUST fall back cleanly to eager and blacklist key!
    mock.fail_end_instantiate = true;
    const auto k_bad = make_key(0, 1024, 0, 1ull, false, 9u);
    CHECK(cache.execute_or_capture(k_bad, true, make_elig(0, 1024), fake_stream, body, flags, replayed, err),
          "capture failure falls back to eager");
    // Body ran once during failed capture recording + once eagerly to actually execute work.
    CHECK(!replayed && body_runs == 2 && cache.stats().capture_failures == 1 && cache.blacklisted_count() == 1,
          "capture failure recorded, key blacklisted, eager executed");

    // Subsequent call to blacklisted key skips capture immediately (no repeated begin_capture overhead!).
    const int prev_begin = mock.begin_calls;
    CHECK(cache.execute_or_capture(k_bad, true, make_elig(0, 1024), fake_stream, body, flags, replayed, err),
          "blacklisted key runs eager directly");
    CHECK(!replayed && mock.begin_calls == prev_begin && body_runs == 3,
          "sticky blacklist prevents repeated capture retries");

    // Now test Anti-Xid deferred destroy: capture a valid graph, then invalidate while stream is capturing!
    mock.fail_end_instantiate = false;
    const auto k_ok = make_key(0, 2048, 0, 1ull, false, 10u);
    CHECK(cache.execute_or_capture(k_ok, true, make_elig(0, 2048), fake_stream, body, flags, replayed, err),
          "capture valid graph k_ok");
    CHECK(cache.size() == 1, "k_ok cached");

    // Simulate an active outer stream capture during invalidation -> destroy MUST be deferred!
    mock.stream_capturing = true;
    const int destroys_before = mock.destroy_calls;
    (void) cache.invalidate_if_epoch_changed(2ull, fake_stream);
    CHECK(mock.destroy_calls == destroys_before && !mock.destroy_called_during_capture,
          "Anti-Xid: zero cudaGraphExecDestroy calls while stream capturing");
    CHECK(cache.deferred_destroy_count() == 1 && cache.stats().deferred_destroys == 1,
          "exec safely queued in deferred_destroy_");

    // End capture -> drain_deferred_destroys safely destroys the queued exec!
    mock.stream_capturing = false;
    const size_t drained = cache.drain_deferred_destroys(fake_stream);
    CHECK(drained == 1 && cache.deferred_destroy_count() == 0 && mock.destroy_calls == destroys_before + 1,
          "deferred exec destroyed cleanly once outside capture");

    std::printf("[Suite 7: Capture-Error Fallback & Anti-Xid Deferred Teardown] -> PASS\n");
    return true;
}

bool test_suite_8_default_zero_untouched_behavior() {
    // 1. Unset STRATA_PF_CUDA_GRAPH -> default MUST be 0 (OFF).
    set_env_var("STRATA_PF_CUDA_GRAPH", nullptr);
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_cuda_graph == 0, "STRATA_PF_CUDA_GRAPH unset defaults to 0");

    // 2. Explicit STRATA_PF_CUDA_GRAPH=0 -> OFF.
    set_env_var("STRATA_PF_CUDA_GRAPH", "0");
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_cuda_graph == 0, "STRATA_PF_CUDA_GRAPH=0 keeps feature OFF");

    // 3. PrefillGraphStageState with default=0 performs ZERO CUDA calls, ZERO allocations, 100% eager!
    PrefillGraphStageState* st = prefill_graph_stage_create_agx(0);
    CHECK(st != nullptr, "stage state allocated");
    prefill_graph_stage_begin_chunk_agx(
        st, /*stage_id=*/0, /*chunk_T=*/2048, /*pos0=*/0,
        reinterpret_cast<const void*>(0x10000), reinterpret_cast<const void*>(0x20000),
        reinterpret_cast<const void*>(0x30000), /*kv_mode=*/0, /*has_handoff=*/false,
        /*lora_loaded=*/false, /*lora_epoch=*/0, /*lora_needs_delta=*/false, /*lora_swap_active=*/false,
        4, 2048, /*chunk_features_ok=*/true, reinterpret_cast<void*>(0xDEADu));
    CHECK(!prefill_graph_stage_chunk_active_agx(st), "default=0 leaves chunk_active=false");

    int eager_runs = 0;
    uint32_t seg_flags = 0;
    bool was_replayed = true;
    std::string err;
    const bool ok = prefill_graph_stage_exec_segment_agx(
        st, make_prefill_segment_id(0, PrefillSegmentKind::kGdnAttention),
        /*segment_eligible=*/true, /*is_dynamic_moe=*/false, reinterpret_cast<void*>(0xDEADu),
        [&]() -> bool { ++eager_runs; seg_flags = 42u; return true; },
        seg_flags, was_replayed, err);
    CHECK(ok && eager_runs == 1 && !was_replayed && seg_flags == 42u,
          "default=0 runs body directly with untouched state");
    prefill_graph_stage_destroy_agx(st);
    CHECK(st == nullptr, "stage state destroyed cleanly with zero GPU calls");

    // 4. Verify explicit STRATA_PF_CUDA_GRAPH=1 / =2 parsing, then restore unset.
    set_env_var("STRATA_PF_CUDA_GRAPH", "1");
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_cuda_graph == 1, "STRATA_PF_CUDA_GRAPH=1 parsed");
    set_env_var("STRATA_PF_CUDA_GRAPH", "2");
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_cuda_graph == 2, "STRATA_PF_CUDA_GRAPH=2 parsed (trace mode)");
    set_env_var("STRATA_PF_CUDA_GRAPH", nullptr);
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_cuda_graph == 0, "restored default=0");

    std::printf("[Suite 8: Default=0 Untouched Behavior & Env Parsing] -> PASS\n");
    return true;
}

bool test_suite_9_40l_segment_plan_physics() {
    // 1. 4x4090 VRAM-resident Qwen4-35B-A3B at C=2048 & C=1024:
    const auto p2048 = prefill_graph_plan_40l_segments(2048, /*all_moe_resident=*/true);
    CHECK(p2048.chunk_eligible, "C=2048 eligible");
    CHECK(p2048.captured_gdn_segs == 30 && p2048.captured_qsa_proj_segs == 10 &&
          p2048.captured_moe_sh_segs == 40 && p2048.captured_moe_fused_segs == 40,
          "C=2048 resident captures 120 segments across 40 layers");
    CHECK(p2048.eager_qsa_core_segs == 10 && p2048.eager_dynamic_moe_segs == 0 && p2048.eager_ple_segs == 1,
          "C=2048 resident keeps only p0-baked QSA core & PLE eager");
    const int32_t saved_2048 = p2048.baseline_launches_est - p2048.graphed_launches_est;
    CHECK(saved_2048 > 1000, "C=2048 resident eliminates >1000 kernel launches per chunk");

    // 2. Short-turn C=512 (below stream_all_min=1024): clean segment split around dynamic MoE!
    const auto p512 = prefill_graph_plan_40l_segments(512, /*all_moe_resident=*/true);
    CHECK(p512.chunk_eligible, "C=512 eligible for dense/GDN/QSA-proj/shared-expert segments");
    CHECK(p512.captured_moe_fused_segs == 0 && p512.eager_dynamic_moe_segs == 40,
          "C=512 splits cleanly around dynamic MoE");
    const int32_t saved_512 = p512.baseline_launches_est - p512.graphed_launches_est;
    CHECK(saved_512 > 600, "C=512 still eliminates >600 launches per chunk");

    // 3. Odd tail T=213: 100% eager fail-closed.
    const auto ptail = prefill_graph_plan_40l_segments(213, /*all_moe_resident=*/true);
    CHECK(!ptail.chunk_eligible && ptail.graphed_launches_est == ptail.baseline_launches_est,
          "odd tail T=213 stays 100% eager");

    std::printf("[Suite 9: 40L Qwen4 Segment Plan Physics] C=2048 saved=%d launches/chunk (%d->%d), C=512 saved=%d (%d->%d) -> PASS\n",
                saved_2048, p2048.baseline_launches_est, p2048.graphed_launches_est,
                saved_512, p512.baseline_launches_est, p512.graphed_launches_est);
    return true;
}

bool test_suite_10_vram_cap_session_split_and_uaf_guard() {
    // 1. Hard VRAM pool cap & free-VRAM floor guard (evicts LRU + trims, then fails closed eager).
    MockGraphBackend mb{};
    mb.mock_graph_used_bytes = 50ull << 20;  // Exceeds 48 MiB cap
    mb.mock_free_vram_bytes  = 650ull << 20; // Below 700 MiB floor
    PrefillGraphCacheConfig cfg{};
    cfg.max_entries = 60;
    cfg.max_graph_pool_bytes = 48ull << 20;
    cfg.min_free_vram_bytes  = 700ull << 20;
    cfg.warmup_hits_before_capture = 1;
    PrefillGraphCache cache(/*device=*/1, cfg, mb.ops());

    auto k_gdn = make_key(1, 512, 0, 0ull, true, make_prefill_segment_id(10, PrefillSegmentKind::kGdnAttention));
    auto k_moe = make_key(1, 512, 0, 0ull, true, make_prefill_segment_id(10, PrefillSegmentKind::kMoeDensePreamble));
    auto elig512 = make_elig(1, 512);
    uint32_t fl = 0; bool rep = false; std::string err;
    int runs = 0;
    // Warmup + capture attempt under low free VRAM -> must skip capture (fail-closed eager) with 0 captures!
    CHECK(cache.execute_or_capture(k_gdn, false, elig512, nullptr, [&] { ++runs; return true; }, fl, rep, err), "warmup under low vram");
    CHECK(cache.execute_or_capture(k_gdn, false, elig512, nullptr, [&] { ++runs; return true; }, fl, rep, err), "fail-closed eager under low vram");
    CHECK(cache.stats().captures == 0 && cache.stats().vram_budget_skips == 1 && runs == 2,
          "low VRAM floor blocks capture and fails closed to eager");

    // 2. Restore healthy VRAM -> capture both GDN (session-dependent) and MoE (session-independent).
    mb.mock_graph_used_bytes = 4ull << 20;
    mb.mock_free_vram_bytes  = 900ull << 20;
    CHECK(cache.execute_or_capture(k_gdn, false, elig512, nullptr, [&] { ++runs; return true; }, fl, rep, err), "capture GDN");
    CHECK(cache.execute_or_capture(k_moe, false, elig512, nullptr, [&] { ++runs; return true; }, fl, rep, err), "warmup MoE");
    CHECK(cache.execute_or_capture(k_moe, false, elig512, nullptr, [&] { ++runs; return true; }, fl, rep, err), "capture MoE");
    CHECK(cache.size() == 2 && cache.contains(k_gdn) && cache.contains(k_moe), "both segments cached");

    // 3. invalidate_session_dependent() MUST purge GDN while preserving MoE across set_session()!
    CHECK(is_prefill_segment_session_dependent(k_gdn.segment_id), "GDN is session-dependent");
    CHECK(!is_prefill_segment_session_dependent(k_moe.segment_id), "MoE preamble is session-independent");
    const size_t purged_s = cache.invalidate_session_dependent(nullptr);
    CHECK(purged_s == 1 && !cache.contains(k_gdn) && cache.contains(k_moe),
          "session invalidation purges only session-dependent segment and keeps MoE warm");
    CHECK(mb.trim_calls >= 1, "trim_graph_mem invoked after eviction/invalidation");

    // 4. High-water chunk_T growth (512 -> 1024 -> 2048) MUST invalidate smaller-T execs (anti-UAF)!
    auto k_moe_1024 = make_key(1, 1024, 0, 0ull, true, make_prefill_segment_id(10, PrefillSegmentKind::kMoeDensePreamble));
    auto elig1024 = make_elig(1, 1024);
    CHECK(cache.execute_or_capture(k_moe_1024, false, elig1024, nullptr, [&] { ++runs; return true; }, fl, rep, err), "warmup 1024 triggers 512 purge");
    CHECK(!cache.contains(k_moe) && cache.stats().growth_invalidations == 1 && cache.max_seen_chunk_t() == 1024,
          "512->1024 chunk growth purges stale 512 exec before scratch realloc");

    // 5. Canonical bucket snapping for STRATA_PP4_MICRO_CHUNK / dynamic shrink compatibility.
    CHECK(prefill_graph_snap_chunk_t(1920) == 1024, "1920 snaps to 1024");
    CHECK(prefill_graph_snap_chunk_t(1536) == 1024, "1536 snaps to 1024");
    CHECK(prefill_graph_snap_chunk_t(768) == 512, "768 snaps to 512");
    CHECK(prefill_graph_snap_chunk_t(2048) == 2048, "2048 stays 2048");
    CHECK(prefill_graph_snap_chunk_t(320) == 320, "tail <512 stays untouched");

    // 6. Env defaults for VRAM caps.
    set_env_var("STRATA_PF_CUDA_GRAPH_CAP", nullptr);
    set_env_var("STRATA_PF_CUDA_GRAPH_MAX_MIB", nullptr);
    set_env_var("STRATA_PF_CUDA_GRAPH_MIN_FREE_MIB", nullptr);
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_cuda_graph_cap == 60 && prefill_env().pf_cuda_graph_max_mib == 48 &&
          prefill_env().pf_cuda_graph_min_free_mib == 700, "safe default VRAM bounds (60 execs / 48 MiB / 700 MiB floor)");

    std::printf("[Suite 10: VRAM Budget Cap, Session-Only Invalidation & Anti-UAF Growth Guard] -> PASS\n");
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_suite_1_desc_pod_and_qsa_step_parity() && ok;
    ok = test_suite_2_key_canonicalization() && ok;
    ok = test_suite_3_shape_and_feature_eligibility() && ok;
    ok = test_suite_4_warmup_capture_replay_and_flags() && ok;
    ok = test_suite_5_lora_epoch_invalidation_and_active_swap_guard() && ok;
    ok = test_suite_6_lru_eviction_order() && ok;
    ok = test_suite_7_capture_error_fallback_and_anti_xid_deferred_destroy() && ok;
    ok = test_suite_8_default_zero_untouched_behavior() && ok;
    ok = test_suite_9_40l_segment_plan_physics() && ok;
    ok = test_suite_10_vram_cap_session_split_and_uaf_guard() && ok;

    std::printf("\n=== agx_prefill_graph_capture_test: %s (failures=%d) ===\n",
                ok ? "ALL 10 SUITES PASS" : "FAILED", g_fail_count);
    return ok ? 0 : 1;
}
