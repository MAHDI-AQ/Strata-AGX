// engine/tests/core/test_tier0_pinned_async_and_bulk_d2d.cpp
// GPU parity & compute-sanitizer (memcheck) test for pinned-async Tier-0 staging and batched inline-PTX bulk D2D:
//   1. STRATA_TIER0_PINNED_ASYNC=1:
//      - Pre-allocated per-GPU pinned staging slab + double-buffered tmp_dev (0 runtime cudaMalloc/cudaFree)
//      - Event-fenced safety: ev_d2h_done gating tmp_dev reuse + per-slot ready_ev + dma_inflight_refs
//      - Concurrent 4-sibling async restore via cudaStreamWaitEvent(restore_s, ready_ev, 0) with 0 CPU sync
//      - Ping-pong GDN active gather (gdn_t2_parity 0/1) + QSA idx metadata + PLE hist bit-exact parity
//      - Eviction while sibling H2D is in flight (zero slot overwrite corruption!)
//   2. STRATA_NO_HOT_DEV_SYNC=1:
//      - Batched inline-PTX bulk D2D copy_physical_page_d2d (single page, all layers x arrays in 1 launch)
//      - Batched inline-PTX bulk D2D shared_kv_clone_prefix (64 fragmented pages in 1 launch)
//      - Bit-exact verification across kKvQ4, kKvInt8, and kKvHybrid vs legacy STRATA_NO_HOT_DEV_SYNC=0.
//
// Run pinned to CUDA2:
//   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 ./test_tier0_pinned_async_and_bulk_d2d
//   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 compute-sanitizer --tool memcheck ./test_tier0_pinned_async_and_bulk_d2d
#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace strata::core;

static int g_fails = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_fails;                                                          \
        }                                                                       \
    } while (0)

#define CUDA_OK(call)                                                           \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n", __FILE__,       \
                         __LINE__, #call, cudaGetErrorString(_e));              \
            ++g_fails;                                                          \
            return;                                                             \
        }                                                                       \
    } while (0)

namespace {

ModelGeometry make_small_geom() {
    ModelGeometry g{};
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_layers = 12;
    g.ssm_state_size = 32;
    g.ssm_v_heads = 8;
    g.ssm_conv_channels = 256;
    g.ssm_d_conv = 4;
    return g;
}

struct MockStageSession {
    SessionState ss{};
    std::vector<QsaState> qsa_vec;
    int32_t* dev_pt = nullptr;
    float* d_gdn = nullptr;
    float* d_gdn_alt = nullptr;
    int32_t* d_gdn_parity = nullptr;
    float* d_ple = nullptr;
    std::vector<float*> d_tails;
    std::vector<float*> d_deads;
    std::vector<int32_t*> d_bpos;

    size_t gdn_floats = 0;
    size_t gdn_ssm_elems = 0;
    size_t gdn_layer_stride = 0;
    size_t tail_floats = 0;
    size_t dead_floats = 0;
    size_t ple_floats = 0;

    bool init(const ModelGeometry& g, const std::shared_ptr<SharedKvArena>& arena, int64_t max_pages,
              int64_t n_gdn, int64_t n_qsa, std::string& err) {
        const auto qs = qsa_shapes(g);
        gdn_ssm_elems = (size_t) g.ssm_state_size * (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size;
        gdn_layer_stride = gdn_ssm_elems + (size_t) g.ssm_conv_channels * (size_t) (g.ssm_d_conv - 1);
        gdn_floats = (size_t) n_gdn * gdn_layer_stride;
        tail_floats = (size_t) (qs.idx_block - 1) * (size_t) qs.idx_dim;
        dead_floats = (size_t) qs.idx_dim;
        ple_floats = (size_t) strata::kernels::NG_HIST * (size_t) strata::kernels::NG_HC_DIM;

        if (cudaMalloc((void**) &dev_pt, (size_t) max_pages * sizeof(int32_t)) != cudaSuccess) return false;
        if (cudaMemset(dev_pt, 0xff, (size_t) max_pages * sizeof(int32_t)) != cudaSuccess) return false;
        ss.shared_kv = shared_kv_create_binding(arena, dev_pt, max_pages, err);
        if (!ss.shared_kv) return false;

        ss.gdn_alloc = n_gdn;
        ss.gdn_ord0 = 0;
        if (cudaMalloc((void**) &d_gdn, gdn_floats * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_gdn_alt, (size_t) n_gdn * gdn_ssm_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_gdn_parity, (size_t) n_gdn * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_ple, ple_floats * sizeof(float)) != cudaSuccess) {
            return false;
        }
        ss.gdn_state = d_gdn;
        ss.gdn_state_alt = d_gdn_alt;
        ss.gdn_t2_parity = d_gdn_parity;
        ss.gdn_bf16_parity = nullptr;
        ss.ple_hist = d_ple;

        ss.qsa_ord0 = 0;
        ss.qsa_alloc = n_qsa;
        qsa_vec.resize((size_t) n_qsa);
        d_tails.resize((size_t) n_qsa, nullptr);
        d_deads.resize((size_t) n_qsa, nullptr);
        d_bpos.resize((size_t) n_qsa, nullptr);
        for (int64_t j = 0; j < n_qsa; ++j) {
            if (cudaMalloc((void**) &d_tails[(size_t) j], tail_floats * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &d_deads[(size_t) j], dead_floats * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &d_bpos[(size_t) j], sizeof(int32_t)) != cudaSuccess) {
                return false;
            }
            qsa_vec[(size_t) j].idx_tail = d_tails[(size_t) j];
            qsa_vec[(size_t) j].idx_dead = d_deads[(size_t) j];
            qsa_vec[(size_t) j].idx_block_pos = d_bpos[(size_t) j];
        }
        ss.qsa_states = qsa_vec.data();
        return true;
    }

    ~MockStageSession() {
        ss.shared_kv.reset();
        if (dev_pt) cudaFree(dev_pt);
        if (d_gdn) cudaFree(d_gdn);
        if (d_gdn_alt) cudaFree(d_gdn_alt);
        if (d_gdn_parity) cudaFree(d_gdn_parity);
        if (d_ple) cudaFree(d_ple);
        for (auto* p : d_tails) if (p) cudaFree(p);
        for (auto* p : d_deads) if (p) cudaFree(p);
        for (auto* p : d_bpos) if (p) cudaFree(p);
    }
};

void test_tier0_pinned_async_zero_malloc_and_concurrent_siblings() {
    std::printf("[Test 1] STRATA_TIER0_PINNED_ASYNC=1 zero-malloc + event-fenced double-buf & sibling wait...\n");
    const ModelGeometry g = make_small_geom();
    constexpr int64_t kMaxPages = 64;
    constexpr int64_t kNGdn = 3;
    constexpr int64_t kNQsa = 2;

    std::string err;
    auto arena = shared_kv_create_arena(g, kNQsa, 0, 256, strata::kernels::kKvQ4, false, true, 0, err);
    CHECK(arena != nullptr);
    if (!arena) return;

    MockStageSession writer;
    CHECK(writer.init(g, arena, kMaxPages, kNGdn, kNQsa, err));
    constexpr int kSiblings = 4;
    MockStageSession siblings[kSiblings];
    for (int s = 0; s < kSiblings; ++s) {
        CHECK(siblings[s].init(g, arena, kMaxPages, kNGdn, kNQsa, err));
    }

    cudaStream_t compute_s = nullptr;
    cudaStream_t restore_s[kSiblings] = {};
    CUDA_OK(cudaStreamCreateWithFlags(&compute_s, cudaStreamNonBlocking));
    for (int s = 0; s < kSiblings; ++s) {
        CUDA_OK(cudaStreamCreateWithFlags(&restore_s[s], cudaStreamNonBlocking));
    }

    // Prepare 16 tokens (4 pages) on writer so snapshot_pages succeeds.
    CHECK(shared_kv_prepare_write(*writer.ss.shared_kv, 0, 16, compute_s, err));
    CUDA_OK(cudaStreamSynchronize(compute_s));

    // Pre-allocate a tight 4 MiB pinned slab (forces slot recycling across 16 captures!).
    shared_kv_tier0_pinned_reset_for_test(0);
    setenv("STRATA_TIER0_PINNED_ASYNC", "1", 1);
    const size_t est_tmp = writer.gdn_floats * sizeof(float) + (size_t(1) << 20);
    CHECK(shared_kv_tier0_pinned_prealloc(0, est_tmp, err, size_t(4) << 20));

    // Small Tier-0 index (max 3 entries -> forces frequent LRU eviction while sibling H2Ds are in flight!).
    SharedKvTier0Index tier0_idx(3, uint64_t(4) << 20);

    std::vector<float> h_gdn_main(writer.gdn_floats);
    std::vector<float> h_gdn_alt((size_t) kNGdn * writer.gdn_ssm_elems);
    std::vector<float> h_expected_gdn(writer.gdn_floats);
    std::vector<float> h_got_gdn(writer.gdn_floats);
    std::vector<float> h_last_pinned_gdn(writer.gdn_floats);
    std::vector<int32_t> h_parity(kNGdn);
    std::vector<float> h_tail(writer.tail_floats);
    std::vector<float> h_dead(writer.dead_floats);
    std::vector<float> h_ple(writer.ple_floats);
    std::vector<float> h_got_tail(writer.tail_floats);
    std::vector<float> h_got_dead(writer.dead_floats);
    std::vector<float> h_got_ple(writer.ple_floats);

    constexpr int kRounds = 16;
    for (int round = 0; round < kRounds; ++round) {
        // Fill writer's ping-pong GDN buffers (mixed parity 0/1 across layers!) + QSA metadata + PLE hist.
        // Note: gdn_state_alt has stride ssm_elems (matching k_gdn_t2_active_copy_layers); conv4 tail
        // [ssm_elems..layer_stride) comes from gdn_state when no separate conv_alt is registered.
        for (int64_t l = 0; l < kNGdn; ++l) {
            h_parity[(size_t) l] = (round + (int) l) & 1;
            for (size_t i = 0; i < writer.gdn_layer_stride; ++i) {
                const float v0 = static_cast<float>((round + 1) * 100 + l * 10) + static_cast<float>(i % 17) * 0.25f;
                const float v1 = -v0 - 0.5f;
                h_gdn_main[(size_t) l * writer.gdn_layer_stride + i] = v0;
                if (i < writer.gdn_ssm_elems) {
                    h_gdn_alt[(size_t) l * writer.gdn_ssm_elems + i] = v1;
                }
                const bool use_alt = (h_parity[(size_t) l] != 0) && (i < writer.gdn_ssm_elems);
                h_expected_gdn[(size_t) l * writer.gdn_layer_stride + i] = use_alt ? v1 : v0;
            }
        }
        for (size_t i = 0; i < writer.tail_floats; ++i) h_tail[i] = static_cast<float>(round * 13 + (int) (i % 29));
        for (size_t i = 0; i < writer.dead_floats; ++i) h_dead[i] = static_cast<float>(round * 17 + (int) (i % 23));
        for (size_t i = 0; i < writer.ple_floats; ++i) h_ple[i] = static_cast<float>(round * 7 + (int) (i % 19)) * 0.125f;

        CUDA_OK(cudaMemcpyAsync(writer.d_gdn, h_gdn_main.data(), writer.gdn_floats * sizeof(float), cudaMemcpyHostToDevice, compute_s));
        CUDA_OK(cudaMemcpyAsync(writer.d_gdn_alt, h_gdn_alt.data(), h_gdn_alt.size() * sizeof(float), cudaMemcpyHostToDevice, compute_s));
        CUDA_OK(cudaMemcpyAsync(writer.d_gdn_parity, h_parity.data(), (size_t) kNGdn * sizeof(int32_t), cudaMemcpyHostToDevice, compute_s));
        for (int64_t j = 0; j < kNQsa; ++j) {
            const int32_t bp = (round + 1) * 10 + (int32_t) j;
            CUDA_OK(cudaMemcpyAsync(writer.d_tails[(size_t) j], h_tail.data(), writer.tail_floats * sizeof(float), cudaMemcpyHostToDevice, compute_s));
            CUDA_OK(cudaMemcpyAsync(writer.d_deads[(size_t) j], h_dead.data(), writer.dead_floats * sizeof(float), cudaMemcpyHostToDevice, compute_s));
            CUDA_OK(cudaMemcpyAsync(writer.d_bpos[(size_t) j], &bp, sizeof(int32_t), cudaMemcpyHostToDevice, compute_s));
        }
        CUDA_OK(cudaMemcpyAsync(writer.d_ple, h_ple.data(), writer.ple_floats * sizeof(float), cudaMemcpyHostToDevice, compute_s));

        // Capture asynchronously on compute_s (ZERO cudaStreamSynchronize, ZERO runtime cudaMalloc!).
        SharedKvTier0StageAnchor anc;
        CHECK(shared_kv_tier0_capture_stage(writer.ss, g, 16, 0, compute_s, anc, err));
        CHECK(anc.pinned_lease != nullptr);
        CHECK(anc.ready_ev() != nullptr);

        // Immediately overwrite writer's live GPU buffers on compute_s to prove double-buffered tmp_dev prevents WAR race!
        CUDA_OK(cudaMemsetAsync(writer.d_gdn, 0x5A, writer.gdn_floats * sizeof(float), compute_s));
        CUDA_OK(cudaMemsetAsync(writer.d_gdn_alt, 0xA5, h_gdn_alt.size() * sizeof(float), compute_s));

        // Insert into Tier-0 index (triggers LRU eviction when > 3 entries!).
        SharedKvTier0Entry ent;
        ent.merkle_key64 = 0x1000ull + (uint64_t) round;
        ent.prefix_tokens = 16;
        ent.last_tick = (uint64_t) round + 1;
        ent.stages.push_back(std::move(anc));
        tier0_idx.put(std::move(ent));

        // Immediately find_copy (zero 62 MiB vector copy!) and attach to ALL 4 sibling restore streams with ZERO CPU sync!
        SharedKvTier0Entry found;
        CHECK(tier0_idx.find_copy(0x1000ull + (uint64_t) round, (uint64_t) round + 100, found));
        CHECK(found.ready_ev[0] != nullptr);
        for (int s = 0; s < kSiblings; ++s) {
            CUDA_OK(cudaMemsetAsync(siblings[s].d_gdn, 0, writer.gdn_floats * sizeof(float), restore_s[s]));
            CHECK(shared_kv_tier0_attach_stage(found.stages[0], siblings[s].ss, g, restore_s[s], err));
        }

        // Verify ALL 4 siblings received BIT-EXACT GDN, QSA idx metadata, and PLE hist!
        for (int s = 0; s < kSiblings; ++s) {
            CUDA_OK(cudaStreamSynchronize(restore_s[s]));
            CUDA_OK(cudaMemcpy(h_got_gdn.data(), siblings[s].d_gdn, writer.gdn_floats * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(h_got_gdn.data(), h_expected_gdn.data(), writer.gdn_floats * sizeof(float)) == 0);
            if (round == kRounds - 1 && s == 0) {
                h_last_pinned_gdn = h_got_gdn;
            }
            for (int64_t j = 0; j < kNQsa; ++j) {
                int32_t got_bp = -1;
                CUDA_OK(cudaMemcpy(h_got_tail.data(), siblings[s].d_tails[(size_t) j], writer.tail_floats * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_got_dead.data(), siblings[s].d_deads[(size_t) j], writer.dead_floats * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(&got_bp, siblings[s].d_bpos[(size_t) j], sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(h_got_tail.data(), h_tail.data(), writer.tail_floats * sizeof(float)) == 0);
                CHECK(std::memcmp(h_got_dead.data(), h_dead.data(), writer.dead_floats * sizeof(float)) == 0);
                CHECK(got_bp == (round + 1) * 10 + (int32_t) j);
            }
            CUDA_OK(cudaMemcpy(h_got_ple.data(), siblings[s].d_ple, writer.ple_floats * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(h_got_ple.data(), h_ple.data(), writer.ple_floats * sizeof(float)) == 0);
        }
    }

    const SharedKvTier0PinnedStats st = shared_kv_tier0_pinned_stats(0);
    std::printf("  stats: runtime_dev_allocs=%llu runtime_dev_frees=%llu captures=%llu attaches=%llu slot_reuses=%llu total_slots=%zu\n",
                (unsigned long long) st.runtime_dev_allocs,
                (unsigned long long) st.runtime_dev_frees,
                (unsigned long long) st.capture_count,
                (unsigned long long) st.attach_count,
                (unsigned long long) st.slot_reuses,
                st.total_slots);
    CHECK(st.runtime_dev_allocs == 0);
    CHECK(st.runtime_dev_frees == 0);
    CHECK(st.capture_count == (uint64_t) kRounds);
    CHECK(st.attach_count == (uint64_t) (kRounds * kSiblings));
    CHECK(st.slot_reuses > 0);

    // Also verify default=0 legacy path still works identically and matches pinned-async byte-for-byte!
    setenv("STRATA_TIER0_PINNED_ASYNC", "0", 1);
    CUDA_OK(cudaMemcpyAsync(writer.d_gdn, h_gdn_main.data(), writer.gdn_floats * sizeof(float), cudaMemcpyHostToDevice, compute_s));
    CUDA_OK(cudaMemcpyAsync(writer.d_gdn_alt, h_gdn_alt.data(), h_gdn_alt.size() * sizeof(float), cudaMemcpyHostToDevice, compute_s));
    CUDA_OK(cudaMemcpyAsync(writer.d_gdn_parity, h_parity.data(), (size_t) kNGdn * sizeof(int32_t), cudaMemcpyHostToDevice, compute_s));
    SharedKvTier0StageAnchor legacy_anc;
    CHECK(shared_kv_tier0_capture_stage(writer.ss, g, 16, 0, compute_s, legacy_anc, err));
    CHECK(legacy_anc.pinned_lease == nullptr);
    CHECK(legacy_anc.gdn_state.size() == writer.gdn_floats * sizeof(float));
    CUDA_OK(cudaMemsetAsync(siblings[0].d_gdn, 0, writer.gdn_floats * sizeof(float), restore_s[0]));
    CHECK(shared_kv_tier0_attach_stage(legacy_anc, siblings[0].ss, g, restore_s[0], err));
    CUDA_OK(cudaStreamSynchronize(restore_s[0]));
    CUDA_OK(cudaMemcpy(h_got_gdn.data(), siblings[0].d_gdn, writer.gdn_floats * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(h_got_gdn.data(), h_expected_gdn.data(), writer.gdn_floats * sizeof(float)) == 0);
    CHECK(std::memcmp(h_got_gdn.data(), h_last_pinned_gdn.data(), writer.gdn_floats * sizeof(float)) == 0);

    tier0_idx.clear();
    for (int s = 0; s < kSiblings; ++s) CUDA_OK(cudaStreamDestroy(restore_s[s]));
    CUDA_OK(cudaStreamDestroy(compute_s));
    shared_kv_tier0_pinned_reset_for_test(0);
}

void test_ptx_bulk_d2d_parity_for_format(int kv_fmt, const char* fmt_name) {
    std::printf("[Test 2:%s] STRATA_NO_HOT_DEV_SYNC=1 batched inline-PTX bulk D2D parity...\n", fmt_name);
    const ModelGeometry g = make_small_geom();
    constexpr int64_t kLayers = 4;
    constexpr int64_t kTotalCells = 1024;  // 256 physical pages
    constexpr int64_t kMaxPages = 128;

    std::string err;
    setenv("STRATA_NO_HOT_DEV_SYNC", "1", 1);
    auto arena = shared_kv_create_arena(g, kLayers, 0, kTotalCells, kv_fmt, false, true, 0, err);
    CHECK(arena != nullptr);
    if (!arena) return;

    cudaStream_t cs = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    int32_t *d_pt_src = nullptr, *d_pt_ptx = nullptr, *d_pt_ref = nullptr, *d_pt_frag = nullptr;
    CUDA_OK(cudaMalloc((void**) &d_pt_src, kMaxPages * sizeof(int32_t)));
    CUDA_OK(cudaMalloc((void**) &d_pt_ptx, kMaxPages * sizeof(int32_t)));
    CUDA_OK(cudaMalloc((void**) &d_pt_ref, kMaxPages * sizeof(int32_t)));
    CUDA_OK(cudaMalloc((void**) &d_pt_frag, kMaxPages * sizeof(int32_t)));

    auto b_src = shared_kv_create_binding(arena, d_pt_src, kMaxPages, err);
    auto b_ptx = shared_kv_create_binding(arena, d_pt_ptx, kMaxPages, err);
    auto b_ref = shared_kv_create_binding(arena, d_pt_ref, kMaxPages, err);
    auto b_frag = shared_kv_create_binding(arena, d_pt_frag, kMaxPages, err);
    CHECK(b_src && b_ptx && b_ref && b_frag);

    // Fragment the free list deliberately so physical pages are non-contiguous!
    for (int p = 0; p < 64; ++p) {
        CHECK(shared_kv_prepare_write(*b_src, p * 4, 4, cs, err));
        CHECK(shared_kv_prepare_write(*b_frag, p * 4, 4, cs, err));
    }
    shared_kv_release_from(*b_frag, 0, cs);
    CUDA_OK(cudaStreamSynchronize(cs));

    // Fill every source physical page across ALL layers x ALL active arrays with unique deterministic bytes!
    for (int64_t l = 0; l < kLayers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = arena->array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(l, arr));
            if (!base) continue;
            std::vector<uint8_t> buf(pb);
            for (int p = 0; p < 64; ++p) {
                const int32_t phys = b_src->host_page_table[p];
                for (size_t i = 0; i < pb; ++i) {
                    buf[i] = static_cast<uint8_t>(((l * 31u + (size_t) arr * 17u + (size_t) p * 13u + i) * 7u + 3u) & 0xFFu);
                }
                CUDA_OK(cudaMemcpy(base + (size_t) phys * pb, buf.data(), pb, cudaMemcpyHostToDevice));
            }
        }
    }

    // 2a. Test single-page PTX bulk D2D (copy_physical_page_d2d) vs reference!
    CHECK(shared_kv_prepare_write(*b_ptx, 0, 8, cs, err));
    CHECK(shared_kv_prepare_write(*b_ref, 0, 8, cs, err));
    const int32_t src_p = b_src->host_page_table[5];
    const int32_t dst_ptx_p = b_ptx->host_page_table[0];
    const int32_t dst_ref_p = b_ref->host_page_table[0];

    setenv("STRATA_NO_HOT_DEV_SYNC", "1", 1);
    CHECK(shared_kv_copy_page_d2d_for_test(*arena, src_p, dst_ptx_p, cs, err));
    setenv("STRATA_NO_HOT_DEV_SYNC", "0", 1);
    CHECK(shared_kv_copy_page_d2d_for_test(*arena, src_p, dst_ref_p, cs, err));
    CUDA_OK(cudaStreamSynchronize(cs));

    for (int64_t l = 0; l < kLayers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = arena->array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(l, arr));
            if (!base) continue;
            std::vector<uint8_t> v_ptx(pb), v_ref(pb);
            CUDA_OK(cudaMemcpy(v_ptx.data(), base + (size_t) dst_ptx_p * pb, pb, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(v_ref.data(), base + (size_t) dst_ref_p * pb, pb, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(v_ptx.data(), v_ref.data(), pb) == 0);
        }
    }

    // 2b. Test multi-page fragmented shared_kv_clone_prefix (64 pages in 1 PTX launch!) vs legacy!
    // Regression test for Blocker #3: deliberately poison from.dev_page_table with stale/corrupted
    // page indices while keeping from.host_page_table valid. PTX bulk D2D MUST upload and use the
    // locked `src_pages` snapshot via per-arena `dev_clone_src_pages` (never raw `from.dev_page_table`)!
    {
        std::vector<int32_t> poisoned((size_t) b_src->max_pages, 999999);
        CUDA_OK(cudaMemcpy(d_pt_src, poisoned.data(), poisoned.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    setenv("STRATA_NO_HOT_DEV_SYNC", "1", 1);
    CHECK(shared_kv_clone_prefix(*b_src, *b_ptx, 64 * 4, cs, err));
    setenv("STRATA_NO_HOT_DEV_SYNC", "0", 1);
    CHECK(shared_kv_clone_prefix(*b_src, *b_ref, 64 * 4, cs, err));
    CUDA_OK(cudaStreamSynchronize(cs));

    for (int64_t l = 0; l < kLayers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = arena->array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(l, arr));
            if (!base) continue;
            std::vector<uint8_t> v_ptx(pb), v_ref(pb);
            for (int p = 0; p < 64; ++p) {
                const int32_t pp = b_ptx->host_page_table[p];
                const int32_t rp = b_ref->host_page_table[p];
                CHECK(pp >= 0 && rp >= 0 && pp != rp);
                CUDA_OK(cudaMemcpy(v_ptx.data(), base + (size_t) pp * pb, pb, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(v_ref.data(), base + (size_t) rp * pb, pb, cudaMemcpyDeviceToHost));
                if (std::memcmp(v_ptx.data(), v_ref.data(), pb) != 0) {
                    std::fprintf(stderr, "MISMATCH %s l=%lld arr=%d page=%d\n", fmt_name, (long long) l, arr, p);
                    ++g_fails;
                    break;
                }
            }
        }
    }

    b_src.reset();
    b_ptx.reset();
    b_ref.reset();
    b_frag.reset();
    CUDA_OK(cudaFree(d_pt_src));
    CUDA_OK(cudaFree(d_pt_ptx));
    CUDA_OK(cudaFree(d_pt_ref));
    CUDA_OK(cudaFree(d_pt_frag));
    CUDA_OK(cudaStreamDestroy(cs));
}

void test_tier0_pinned_slab_exhaustion_pre_evict_and_retry() {
    std::printf("[Test 1b] STRATA_TIER0_PINNED_ASYNC=1 slab-exhaustion pre-evict & retry (total_bytes < max_bytes)...\n");
    const ModelGeometry g = make_small_geom();
    constexpr int64_t kMaxPages = 64;
    constexpr int64_t kNGdn = 3;
    constexpr int64_t kNQsa = 2;

    std::string err;
    auto arena = shared_kv_create_arena(g, kNQsa, 0, 256, strata::kernels::kKvQ4, false, true, 0, err);
    CHECK(arena != nullptr);
    if (!arena) return;

    MockStageSession writer;
    CHECK(writer.init(g, arena, kMaxPages, kNGdn, kNQsa, err));
    cudaStream_t cap_s = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking));
    CHECK(shared_kv_prepare_write(*writer.ss.shared_kv, 0, 16, cap_s, err));
    CUDA_OK(cudaStreamSynchronize(cap_s));

    // Tiny 2 MiB pinned slab (~2-4 slots) vs huge 64 MiB index budget so the GPU slab fills while
    // index total_bytes() << max_bytes() (simulating uneven GDN split or large STRATA_SHARED_KV_TIER0_MAX_MIB).
    shared_kv_tier0_pinned_reset_for_test(0);
    setenv("STRATA_TIER0_PINNED_ASYNC", "1", 1);
    const size_t est_tmp = writer.gdn_floats * sizeof(float) + (size_t(1) << 20);
    CHECK(shared_kv_tier0_pinned_prealloc(0, est_tmp, err, size_t(2) << 20));
    SharedKvTier0Index idx(64, uint64_t(64) << 20);

    uint64_t k = 1;
    while (!shared_kv_tier0_pinned_slab_full(0) && k <= 32) {
        SharedKvTier0StageAnchor anc;
        err.clear();
        CHECK(shared_kv_tier0_capture_stage(writer.ss, g, 16, 0, cap_s, anc, err));
        SharedKvTier0Entry ent;
        ent.merkle_key64 = 0xBEEF0000ull + k;
        ent.prefix_tokens = 16;
        ent.last_tick = k;
        ent.stages.push_back(std::move(anc));
        idx.put(std::move(ent));
        ++k;
    }
    CHECK(shared_kv_tier0_pinned_slab_full(0));
    CHECK(shared_kv_tier0_pinned_free_slots(0) == 0);
    CHECK(idx.total_bytes() < idx.max_bytes());

    // Direct capture without eviction MUST fail cleanly with the slab-exhausted error classifier.
    {
        SharedKvTier0StageAnchor anc_fail;
        std::string fail_err;
        const bool ok_direct = shared_kv_tier0_capture_stage(writer.ss, g, 16, 0, cap_s, anc_fail, fail_err);
        CHECK(!ok_direct);
        CHECK(shared_kv_tier0_is_slab_exhausted_error(fail_err));
    }

    // 8 consecutive captures with slab-full pre-eviction MUST all succeed with 0 starvation and 0 runtime cudaMalloc!
    for (uint64_t step = 0; step < 8; ++step) {
        while (shared_kv_tier0_pinned_slab_full(0) && idx.evict_oldest() > 0) {
        }
        CHECK(shared_kv_tier0_pinned_free_slots(0) >= 1);
        SharedKvTier0StageAnchor anc;
        err.clear();
        CHECK(shared_kv_tier0_capture_stage(writer.ss, g, 16, 0, cap_s, anc, err));
        SharedKvTier0Entry ent;
        ent.merkle_key64 = 0xCAFE0000ull + step;
        ent.prefix_tokens = 16;
        ent.last_tick = k + step;
        ent.stages.push_back(std::move(anc));
        idx.put(std::move(ent));
    }
    CUDA_OK(cudaStreamSynchronize(cap_s));
    const auto st_end = shared_kv_tier0_pinned_stats(0);
    CHECK(st_end.runtime_dev_allocs == 0);
    CHECK(st_end.runtime_dev_frees == 0);
    CHECK(st_end.slot_reuses >= 8);

    idx.clear();
    CUDA_OK(cudaStreamDestroy(cap_s));
    shared_kv_tier0_pinned_reset_for_test(0);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::fprintf(stderr, "test_tier0_pinned_async_and_bulk_d2d: no CUDA device available\n");
        return 77;
    }
    test_tier0_pinned_async_zero_malloc_and_concurrent_siblings();
    test_tier0_pinned_slab_exhaustion_pre_evict_and_retry();
    test_ptx_bulk_d2d_parity_for_format(strata::kernels::kKvQ4, "kKvQ4");
    test_ptx_bulk_d2d_parity_for_format(strata::kernels::kKvInt8, "kKvInt8");
    test_ptx_bulk_d2d_parity_for_format(strata::kernels::kKvHybrid, "kKvHybrid");
    if (g_fails == 0) {
        std::printf("test_tier0_pinned_async_and_bulk_d2d: ALL PASSED\n");
        return 0;
    }
    std::printf("test_tier0_pinned_async_and_bulk_d2d: %d FAILED\n", g_fails);
    return 1;
}
