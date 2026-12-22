// White-box Tier 0 reproducer & guard test for P0-1:
// Parallel multi-stage snapshot parking across kv_mode=0 (resident VRAM pools) ->
// kv_mode=1 (UVA mapped host K/V pools + device idx_pooled + stage/device/extent validation)
// with bounded ConversationCache eviction (evictions_total > 0) and deterministic host-staged fallback.
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

namespace {

int g_checks = 0;

void require(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void require_cuda(cudaError_t e, const char* msg) {
    ++g_checks;
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

ModelGeometry make_compact_geometry() {
    ModelGeometry g{};
    g.n_layers = 8;
    g.qsa_interval = 4;   // 2 QSA layers (layers 3 and 7)
    g.n_head = 8;
    g.n_head_kv = 2;
    g.head_dim = 64;
    g.n_rot = 32;
    g.idx_q_heads = 4;
    g.idx_key_dim = 64;
    g.ssm_state_size = 32;
    g.ssm_v_heads = 4;
    g.ssm_value_dim = 128;
    g.ssm_conv_channels = 256;
    g.ssm_d_conv = 4;
    g.hc = 4;
    g.n_embd = 128;
    g.n_vocab = 256;
    return g;
}

struct StageKvFixture {
    int dev = 0;
    bool idx_fp16 = false;
    QsaState st{};
    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;
    std::vector<uint8_t> k_expected;
    std::vector<uint8_t> v_expected;
    std::vector<uint8_t> idx_expected;

    StageKvFixture(const ModelGeometry& g, int device_id, int mode, int64_t n_pages, int64_t n_slots,
                   bool use_idx_fp16, uint8_t seed_tag)
        : dev(device_id), idx_fp16(use_idx_fp16) {
        require_cuda(cudaSetDevice(dev), "StageKvFixture cudaSetDevice");
        st.kv_mode = mode;
        st.kv_q4 = true;
        st.idx_pooled_fp16 = use_idx_fp16;
        st.n_pages = n_pages;
        st.n_slots = n_slots;
        st.max_cells = n_pages * 4;
        st.idx_pooled_rows = (mode == 2) ? 2 : (st.max_cells / 4 + 2);

        const size_t per = (size_t) kv_q4_bytes_per_head((int) g.head_dim);
        const size_t slot_bytes = (size_t) st.n_slots * 4 * (size_t) g.n_head_kv * per;
        const size_t full_bytes = (size_t) st.max_cells * (size_t) g.n_head_kv * per;
        const size_t idx_elem = use_idx_fp16 ? sizeof(uint16_t) : sizeof(float);
        const size_t idx_bytes = (size_t) st.idx_pooled_rows * (size_t) g.idx_key_dim * idx_elem;

        alloc_dev(st.k_q4, slot_bytes);
        alloc_dev(st.v_q4, slot_bytes);
        alloc_dev(st.page_table, (size_t) st.n_pages * sizeof(int32_t));
        alloc_dev(st.idx_pooled, idx_bytes);

        if (mode == 1) {
            st.map.n_blocks = st.n_pages;
            st.map.n_slots = st.n_slots;
            alloc_dev(st.map.page_table, (size_t) st.n_pages * sizeof(int32_t));
            alloc_dev(st.map.slot_block, (size_t) st.n_slots * sizeof(int32_t));
            alloc_dev(st.map.slot_stamp, (size_t) st.n_slots * sizeof(uint64_t));
            alloc_dev(st.map.slot_ref, (size_t) st.n_slots * sizeof(uint32_t));
            alloc_dev(st.map.ctl, 16 * sizeof(uint32_t));
            alloc_dev(st.map.miss_block, (size_t) st.n_slots * sizeof(int32_t));
            alloc_dev(st.map.miss_slot, (size_t) st.n_slots * sizeof(int32_t));
        }

        k_expected.resize(full_bytes);
        v_expected.resize(full_bytes);
        idx_expected.resize(idx_bytes);
        for (size_t i = 0; i < full_bytes; ++i) {
            k_expected[i] = (uint8_t) ((seed_tag * 37u + i * 13u + 5u) & 0xFFu);
            v_expected[i] = (uint8_t) ((seed_tag * 53u + i * 29u + 11u) & 0xFFu);
        }
        for (size_t i = 0; i < idx_bytes; ++i) {
            idx_expected[i] = (uint8_t) ((seed_tag * 71u + i * 17u + 3u) & 0xFFu);
        }

        if (mode == 0) {
            require_cuda(cudaMemcpy(st.k_q4, k_expected.data(), full_bytes, cudaMemcpyHostToDevice), "fill dev k_q4");
            require_cuda(cudaMemcpy(st.v_q4, v_expected.data(), full_bytes, cudaMemcpyHostToDevice), "fill dev v_q4");
            std::vector<int32_t> ident((size_t) st.n_pages);
            for (int64_t p = 0; p < st.n_pages; ++p) ident[(size_t) p] = (int32_t) p;
            require_cuda(cudaMemcpy(st.page_table, ident.data(), ident.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                         "fill ident page_table");
        } else {
            // Allocate mapped host pool identically to layer.cpp:kv_host_alloc + cudaHostGetDevicePointer.
            const size_t total_host = full_bytes * 2 + 1024;
            uint8_t* h_raw = nullptr;
            void* d_alias = nullptr;
            require_cuda(cudaHostAlloc((void**) &h_raw, total_host, cudaHostAllocMapped | cudaHostAllocPortable),
                         "cudaHostAlloc mapped host KV");
            host_allocs.push_back(h_raw);
            require_cuda(cudaHostGetDevicePointer(&d_alias, h_raw, 0), "cudaHostGetDevicePointer");
            st.host_base = h_raw;
            st.host_bytes = total_host;
            st.host_registered = false;
            std::memcpy(h_raw, k_expected.data(), full_bytes);
            std::memcpy(h_raw + full_bytes, v_expected.data(), full_bytes);
            uint8_t* d_bytes = static_cast<uint8_t*>(d_alias);
            st.host.k_q4 = d_bytes;
            st.host.v_q4 = d_bytes + full_bytes;

            require_cuda(cudaMemset(st.k_q4, 0, slot_bytes), "zero slot k_q4");
            require_cuda(cudaMemset(st.v_q4, 0, slot_bytes), "zero slot v_q4");
        }
        require_cuda(cudaMemcpy(st.idx_pooled, idx_expected.data(), idx_bytes, cudaMemcpyHostToDevice),
                     "fill dev idx_pooled");
        require_cuda(cudaDeviceSynchronize(), "StageKvFixture sync");
    }

    ~StageKvFixture() {
        (void) cudaSetDevice(dev);
        for (void* p : dev_allocs) if (p) (void) cudaFree(p);
        for (void* p : host_allocs) if (p) (void) cudaFreeHost(p);
    }

    StageKvFixture(const StageKvFixture&) = delete;
    StageKvFixture& operator=(const StageKvFixture&) = delete;

    template <class T>
    void alloc_dev(T*& ptr, size_t bytes) {
        void* raw = nullptr;
        require_cuda(cudaMalloc(&raw, std::max<size_t>(bytes, 16)), "cudaMalloc");
        dev_allocs.push_back(raw);
        ptr = static_cast<T*>(raw);
    }
};

void verify_saved_bytes(const ConversationKv& kv, const StageKvFixture& fx, const ModelGeometry& g,
                        int64_t upto, bool with_index, const char* label) {
    const int64_t cells = ((upto + 3) / 4) * 4;
    const size_t per = (size_t) kv_q4_bytes_per_head((int) g.head_dim);
    const size_t kv_bytes = (size_t) cells * (size_t) g.n_head_kv * per;
    require(kv.k.size() == kv_bytes, label);
    require(kv.v.size() == kv_bytes, label);

    std::vector<uint8_t> got_k(kv_bytes, 0), got_v(kv_bytes, 0);
    require(kv.k.visit(0, kv_bytes, [&](const uint8_t* p, size_t n, size_t at) {
        std::memcpy(got_k.data() + at, p, n);
        return true;
    }), label);
    require(kv.v.visit(0, kv_bytes, [&](const uint8_t* p, size_t n, size_t at) {
        std::memcpy(got_v.data() + at, p, n);
        return true;
    }), label);
    require(std::memcmp(got_k.data(), fx.k_expected.data(), kv_bytes) == 0, "saved K bytes exact");
    require(std::memcmp(got_v.data(), fx.v_expected.data(), kv_bytes) == 0, "saved V bytes exact");

    if (with_index && upto > 0) {
        const size_t elem = fx.idx_fp16 ? sizeof(uint16_t) : sizeof(float);
        const size_t pooled_rows = (size_t) (upto / 4 + 1);
        const size_t idx_bytes = pooled_rows * (size_t) g.idx_key_dim * elem;
        require(kv.pooled.size() == idx_bytes, "saved pooled index byte width matches fp16/fp32");
        std::vector<uint8_t> got_idx(idx_bytes, 0);
        require(kv.pooled.visit(0, idx_bytes, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(got_idx.data() + at, p, n);
            return true;
        }), label);
        require(std::memcmp(got_idx.data(), fx.idx_expected.data(), idx_bytes) == 0, "saved idx_pooled bytes exact");
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool stock_q3s = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stock-q3s") == 0) stock_q3s = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void) cudaGetLastError();
        std::printf("SKIPPED: no CUDA device available\n");
        return 77;
    }
    require_cuda(cudaSetDevice(0), "initial cudaSetDevice(0)");

    const ModelGeometry g = make_compact_geometry();
    const bool use_fp16_idx = stock_q3s || (std::getenv("STRATA_QSA_IDX_FP16") != nullptr &&
                                            std::atoi(std::getenv("STRATA_QSA_IDX_FP16")) != 0);
    conversation_snapshot_reset_stage_guard_hits();

    // 1. Bounded ConversationCache eviction exercise (evictions_total > 0):
    //    Park 5 distinct kv_mode=0 burst snapshots into a 2-slot cache so >= 3 evictions occur.
    ConversationCache cache(/*max_bytes=*/64ull << 20, /*max_slots=*/2);
    constexpr int64_t kBurstPages = 48;   // 192 cells (sanitizer-bounded <= 512)
    constexpr int64_t kBurstUpto = 180;
    StageKvFixture burst_stage0(g, 0, /*mode=*/0, kBurstPages, kBurstPages, use_fp16_idx, 0x11);

    for (int conv = 0; conv < 5; ++conv) {
        const size_t need = conversation_kv_bytes(burst_stage0.st, g, kBurstUpto, true);
        require(need > 0, "burst kv_need > 0");
        const bool staged_on = conversation_park_async_begin(need);
        SavedConversation img;
        img.geometry[0] = 1;
        img.live.ids.resize((size_t) kBurstUpto);
        for (size_t t = 0; t < img.live.ids.size(); ++t) img.live.ids[t] = (int32_t) (conv * 1000 + (int) t + 1);
        img.kv.resize(1);
        std::string err;
        require(conversation_kv_save(img.kv[0], burst_stage0.st, g, kBurstUpto, true, err),
                ("burst kv_mode=0 save failed: " + err).c_str());
        if (staged_on) {
            require(conversation_park_async_launch(err), ("burst park launch failed: " + err).c_str());
            conversation_park_join();
        }
        verify_saved_bytes(img.kv[0], burst_stage0, g, kBurstUpto, true, "burst kv_mode=0 verify");
        require(cache.put(std::move(img)), "cache.put burst snapshot");
    }
    require(cache.evictions() >= 3, "ConversationCache evictions_total > 0");

    // 2. Deterministic burst196 (kv_mode=0) -> 400k-cold (kv_mode=1, parallel 4-stage park) transition:
    //    Stage states hold authoritative K/V in UVA mapped host memory (st.host.*) while idx_pooled stays on GPU,
    //    and a stage-4 draft ring (kv_mode=2) parks concurrently across 4 parallel worker threads.
    constexpr int kStages = 4;
    constexpr int64_t kColdPages = 96;    // 384 cells > kColdSlots * 4 (sanitizer-bounded <= 512)
    constexpr int64_t kColdSlots = 32;    // 128 resident cells (< 384 total -> kv_mode=1 streamed)
    constexpr int64_t kColdUpto = 364;

    std::vector<std::unique_ptr<StageKvFixture>> cold_stages;
    for (int s = 0; s < kStages; ++s) {
        const int stage_dev = (dev_count > 1) ? (s % dev_count) : 0;
        cold_stages.push_back(std::make_unique<StageKvFixture>(
            g, stage_dev, /*mode=*/1, kColdPages, kColdSlots, use_fp16_idx, (uint8_t) (0x30 + s)));
    }
    StageKvFixture cold_draft(g, (dev_count > 1) ? (dev_count - 1) : 0,
                              /*mode=*/2, kColdPages, /*n_slots=*/16, false, 0x77);

    std::array<ConversationKv, kStages> stage_snaps;
    ConversationKv draft_snap;
    std::array<std::string, kStages> stage_errs;
    std::string draft_err;
    std::atomic<int> parallel_failures{0};
    // ParkAsync a[dev] is one slot per physical CUDA device; serialize begin/save/launch/join per physical
    // device ordinal when multiple virtual stages share a GPU (e.g. single-GPU CUDA_VISIBLE_DEVICES runs),
    // while distinct GPUs execute concurrently.
    std::array<std::mutex, 16> per_dev_park_mu;

    std::vector<std::thread> workers;
    workers.reserve(kStages);
    for (int s = 0; s < kStages; ++s) {
        workers.emplace_back([&, s] {
            const int stage_dev = cold_stages[(size_t) s]->dev;
            std::lock_guard<std::mutex> dev_lk(per_dev_park_mu[(size_t) (stage_dev & 15)]);
            (void) cudaSetDevice(stage_dev);
            const QsaState& qst = cold_stages[(size_t) s]->st;
            size_t need = conversation_kv_bytes(qst, g, kColdUpto, true);
            if (s == kStages - 1) need += conversation_kv_bytes(cold_draft.st, g, kColdUpto, false);
            const bool begun = conversation_park_async_begin(need);
            bool ok = conversation_kv_save(stage_snaps[(size_t) s], qst, g, kColdUpto, true, stage_errs[(size_t) s]);
            if (ok && s == kStages - 1) {
                ok = conversation_kv_save(draft_snap, cold_draft.st, g, kColdUpto, false, draft_err);
            }
            if (begun) {
                std::string lerr;
                if (!conversation_park_async_launch(lerr)) {
                    ok = false;
                    stage_errs[(size_t) s] = lerr;
                }
                conversation_park_join();
            }
            if (!ok) parallel_failures.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& th : workers) th.join();

    // Dedicated race-free check for ScopedCudaDevice auto-binding when multi-GPU is visible:
    // begin() on device 0, flip thread active device to 1 *after* begin(), verify conversation_kv_save()
    // rebinds device 0 cleanly, then restore device 0 for launch/join.
    if (dev_count > 1) {
        require_cuda(cudaSetDevice(0), "set dev 0 before post-begin mismatch test");
        const size_t need0 = conversation_kv_bytes(burst_stage0.st, g, kBurstUpto, true);
        const bool begun0 = conversation_park_async_begin(need0);
        require_cuda(cudaSetDevice(1), "flip active thread device to 1 after begin");
        const uint64_t hits_before = conversation_snapshot_stage_guard_hits();
        ConversationKv mismatch_snap;
        std::string merr;
        require(conversation_kv_save(mismatch_snap, burst_stage0.st, g, kBurstUpto, true, merr),
                ("post-begin wrong-device save failed: " + merr).c_str());
        require_cuda(cudaSetDevice(0), "restore dev 0 for launch");
        if (begun0) {
            require(conversation_park_async_launch(merr), ("post-begin launch failed: " + merr).c_str());
            conversation_park_join();
            require(conversation_snapshot_stage_guard_hits() > hits_before,
                    "ScopedCudaDevice incremented stage_guard_hits on mismatched worker device");
        }
        verify_saved_bytes(mismatch_snap, burst_stage0, g, kBurstUpto, true, "post-begin wrong-device verify");
    }

    for (int s = 0; s < kStages; ++s) {
        if (!stage_errs[(size_t) s].empty()) {
            std::fprintf(stderr, "stage %d error: %s\n", s, stage_errs[(size_t) s].c_str());
        }
    }
    if (!draft_err.empty()) std::fprintf(stderr, "draft error: %s\n", draft_err.c_str());
    require(parallel_failures.load() == 0, "parallel 4-stage burst->cold kv_mode=1 park succeeded with 0 errors");

    for (int s = 0; s < kStages; ++s) {
        verify_saved_bytes(stage_snaps[(size_t) s], *cold_stages[(size_t) s], g, kColdUpto, true,
                           "cold kv_mode=1 stage bytes");
    }
    verify_saved_bytes(draft_snap, cold_draft, g, kColdUpto, false, "cold kv_mode=2 draft bytes");

    // 3. Adversarial out-of-extent / host-backed pointer under kv_mode=0 + lost-prefix cold fallback:
    {
        StageKvFixture adv(g, 0, /*mode=*/0, /*n_pages=*/32, /*n_slots=*/32, use_fp16_idx, 0x99);
        // Shrink device allocation behind k_q4 to 16 bytes while st.k_q4 is replaced by a pinned host buffer
        // so an unvalidated D2D stage copy would fail or read out of extent; valid_device_source must catch it
        // and route cleanly through host_staged_fallback_copy.
        uint8_t* saved_dev_k = adv.st.k_q4;
        uint8_t* host_k = nullptr;
        require_cuda(cudaHostAlloc((void**) &host_k, adv.k_expected.size(), cudaHostAllocMapped), "adv host_k");
        std::memcpy(host_k, adv.k_expected.data(), adv.k_expected.size());
        adv.st.k_q4 = host_k;

        const size_t adv_need = conversation_kv_bytes(adv.st, g, 96, true);
        const bool adv_begun = conversation_park_async_begin(adv_need);
        ConversationKv adv_snap;
        std::string adv_err;
        require(conversation_kv_save(adv_snap, adv.st, g, 96, true, adv_err),
                ("adversarial host-backed kv_mode=0 fallback failed: " + adv_err).c_str());
        if (adv_begun) {
            require(conversation_park_async_launch(adv_err), ("adv launch failed: " + adv_err).c_str());
            conversation_park_join();
        }
        verify_saved_bytes(adv_snap, adv, g, 96, true, "adversarial fallback bytes exact");

        // Healthy prefix reuse (> 0 reused bytes) followed by eviction-truncated prefix -> cold re-park (0 reused bytes):
        size_t reused_ok = 0;
        require(conversation_kv_save(adv_snap, adv.st, g, 96, true, adv_err, /*unchanged_tokens=*/64, &reused_ok),
                ("intact prefix warm save failed: " + adv_err).c_str());
        require(reused_ok > 0, "intact prefix reused > 0 bytes");

        adv_snap.pooled.resize(0);
        size_t reused_bytes = 0;
        require(conversation_kv_save(adv_snap, adv.st, g, 96, true, adv_err, /*unchanged_tokens=*/64, &reused_bytes),
                ("lost prefix cold re-park failed: " + adv_err).c_str());
        require(reused_bytes == 0, "lost prefix degraded cleanly to cold re-park");
        verify_saved_bytes(adv_snap, adv, g, 96, true, "post-degrade cold re-park bytes exact");

        adv.st.k_q4 = saved_dev_k;
        require_cuda(cudaFreeHost(host_k), "free adv host_k");
    }

    // 4. Restore round-trip verification on kv_mode=1 target state:
    {
        StageKvFixture restored_target(g, 0, /*mode=*/1, kColdPages, kColdSlots, use_fp16_idx, 0x01);
        std::string rerr;
        require(conversation_kv_restore(stage_snaps[0], restored_target.st, g, kColdUpto, true, rerr),
                ("kv_mode=1 restore failed: " + rerr).c_str());
        require_cuda(cudaDeviceSynchronize(), "post-restore sync");
        uint64_t fp = 0;
        require(conversation_kv_verify(stage_snaps[0], restored_target.st, g, kColdUpto, true, fp, rerr),
                ("kv_mode=1 verify failed: " + rerr).c_str());
        require(fp != 0, "kv_mode=1 fingerprint non-zero");
    }

    const uint64_t guard_hits = conversation_snapshot_stage_guard_hits();
    if (stock_q3s) {
        require(guard_hits > 0, "stock-q3-s stage guard / host-staged fallback reachability hits > 0");
    }
    require_cuda(cudaGetLastError(), "zero sticky CUDA error at exit");

    std::printf("PASS: conversation_snapshot_stage_park_test (%d checks, evictions=%zu, stage_guard_hits=%llu, stock_q3s=%d)\n",
                g_checks, cache.evictions(), (unsigned long long) guard_hits, stock_q3s ? 1 : 0);
    return 0;
}
