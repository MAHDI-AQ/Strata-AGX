// tests/graph/cuda_graph_shape_switch_and_eviction_test.cu
// Tier 0 white-box verification for CUDA Graph Capture, Shape Switching & Eviction:
//   1. STRATA_GRAPH_KEY_COLLAPSE=1 & Verifier::batch_s_tier(S) tier bucketing across rapid
//      shape switches (S in {1..8} collapsing onto tier {1, 4, 8}), bit-exact vs eager launch.
//   2. Bounded LRU cudaGraphExec_t cache eviction across 12 shape transitions (evictions > 0,
//      live_handles <= cap, 0 leaked handles at teardown, clean re-capture after eviction).
//   3. Uniform-priority (flags = 0) vs mixed-priority fork-join (cudaGraphInstantiateFlagUseNodePriority,
//      L362/L364) capture, upload, and replay with 0 CUDA errors.

#include "strata/core/graph.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/native_moe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#define CHECK_CUDA(expr)                                                                                  \
    do {                                                                                                  \
        const cudaError_t err__ = (expr);                                                                 \
        if (err__ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            return 1;                                                                                     \
        }                                                                                                 \
    } while (0)

#define TEST_ASSERT(cond, msg)                                                           \
    do {                                                                                 \
        ++g_assertions;                                                                  \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

namespace {

template <typename PtrT>
cudaError_t cuda_malloc_zero(PtrT** ptr, size_t bytes) {
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (e != cudaSuccess || bytes == 0) return e;
    e = cudaMemset(*ptr, 0, bytes);
    if (e != cudaSuccess) return e;
    return cudaDeviceSynchronize();
}

int g_assertions = 0;

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

int test_graph_key_collapse_and_shape_switch(bool stock_mode, cudaStream_t st) {
    using namespace strata::core;
    using namespace strata::kernels;

    const bool collapse_on = Verifier::graph_key_collapse_on();
    if (stock_mode && env_on("STRATA_GRAPH_KEY_COLLAPSE")) {
        TEST_ASSERT(collapse_on, "STRATA_GRAPH_KEY_COLLAPSE=1 failed to activate Verifier::graph_key_collapse_on()");
    } else if (!env_on("STRATA_GRAPH_KEY_COLLAPSE")) {
        TEST_ASSERT(!collapse_on, "Verifier::graph_key_collapse_on() unexpectedly active in baseline mode");
    }

    TEST_ASSERT(Verifier::batch_s_tier(1) == 1, "batch_s_tier(1) != 1");
    TEST_ASSERT(Verifier::batch_s_tier(2) == 4 && Verifier::batch_s_tier(4) == 4, "batch_s_tier(2..4) != 4");
    TEST_ASSERT(Verifier::batch_s_tier(5) == 8 && Verifier::batch_s_tier(8) == 8, "batch_s_tier(5..8) != 8");

    native_moe_combine_set_enabled(true);
    constexpr int64_t kEmbd = 256;
    constexpr int64_t kTopK = 4;
    constexpr int kMaxS = 8;

    float *d_parts = nullptr, *d_weights = nullptr, *d_shared = nullptr;
    float *d_out_graph = nullptr, *d_out_eager = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_parts, (size_t) (kMaxS * kTopK * kEmbd) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_weights, (size_t) (kMaxS * kTopK) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_shared, (size_t) (kMaxS * kEmbd) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_out_graph, (size_t) (kMaxS * kEmbd) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_out_eager, (size_t) (kMaxS * kEmbd) * sizeof(float)));

    GraphRegistry reg(st);
    int collapse_reuse_hits = 0;
    const int shape_sequence[9] = {1, 2, 3, 4, 5, 6, 7, 8, 5};

    for (int step = 0; step < 9; ++step) {
        const int active_S = shape_sequence[step];
        const int graph_S = collapse_on ? Verifier::batch_s_tier(active_S) : active_S;

        std::vector<float> h_parts((size_t) (kMaxS * kTopK * kEmbd), 0.0f);
        std::vector<float> h_weights((size_t) (kMaxS * kTopK), 0.0f);
        std::vector<float> h_shared((size_t) (kMaxS * kEmbd), 0.0f);

        for (int s = 0; s < active_S; ++s) {
            for (int64_t d = 0; d < kEmbd; ++d) {
                h_shared[(size_t) (s * kEmbd + d)] = 0.05f * (float) ((step + s + d) % 19);
            }
            for (int64_t k = 0; k < kTopK; ++k) {
                h_weights[(size_t) (s * kTopK + k)] = 0.25f;
                for (int64_t d = 0; d < kEmbd; ++d) {
                    h_parts[(size_t) ((s * kTopK + k) * kEmbd + d)] = 0.1f * (float) ((step * 3 + s + k + d) % 23);
                }
            }
        }
        // Inactive padded slots [active_S .. graph_S) carry zero weights & zero shared -> safe under collapsed tier graph!
        CHECK_CUDA(cudaMemcpyAsync(d_parts, h_parts.data(), h_parts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_weights, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_shared, h_shared.data(), h_shared.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemsetAsync(d_out_graph, 0xCD, (size_t) (kMaxS * kEmbd) * sizeof(float), st));
        CHECK_CUDA(cudaMemsetAsync(d_out_eager, 0xAB, (size_t) (kMaxS * kEmbd) * sizeof(float), st));

        const size_t caps_before = reg.captures();
        std::string err;
        TEST_ASSERT(reg.record(LayerType::GDN, graph_S, [&]() {
            native_moe_combine_multi(d_parts, d_weights, d_shared, d_out_graph, kEmbd, kTopK, graph_S, st);
        }, err), ("GraphRegistry::record failed: " + err).c_str());

        if (reg.captures() == caps_before) ++collapse_reuse_hits;
        TEST_ASSERT(reg.launch(LayerType::GDN, graph_S, /*timeout_ms=*/5000, err),
                    ("GraphRegistry::launch failed: " + err).c_str());

        // Eager reference on exact active_S
        native_moe_combine_multi(d_parts, d_weights, d_shared, d_out_eager, kEmbd, kTopK, active_S, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> got((size_t) (active_S * kEmbd)), ref((size_t) (active_S * kEmbd));
        CHECK_CUDA(cudaMemcpy(got.data(), d_out_graph, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref.data(), d_out_eager, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        TEST_ASSERT(got == ref, "Captured graph replay output differed from eager execution across shape switch");
    }

    if (collapse_on) {
        // S in {1..8} collapses onto only 3 distinct tiers {1, 4, 8} -> 6 cache reuse hits across 9 steps!
        TEST_ASSERT(reg.captures() == 3 && collapse_reuse_hits == 6,
                    "STRATA_GRAPH_KEY_COLLAPSE=1 failed to collapse 8 shapes into 3 tiers {1,4,8}");
    } else {
        // Uncollapsed: 8 distinct shapes captured + 1 replay hit on trailing S=5
        TEST_ASSERT(reg.captures() == 8 && collapse_reuse_hits == 1,
                    "Uncollapsed GraphRegistry did not record 8 distinct shapes");
    }

    std::printf("  [GRAPH-1] shape-switch & key-collapse PASS (collapse_on=%d captures=%zu reuses=%d)\n",
                collapse_on ? 1 : 0, reg.captures(), collapse_reuse_hits);

    cudaFree(d_parts);
    cudaFree(d_weights);
    cudaFree(d_shared);
    cudaFree(d_out_graph);
    cudaFree(d_out_eager);
    return 0;
}

int test_lru_eviction_and_zero_handle_leaks(cudaStream_t st) {
    using namespace strata::kernels;
    constexpr size_t kCacheCap = 3;
    constexpr int64_t kCols = 128;
    constexpr int kMaxRows = 16;

    float* d_buf = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_buf, (size_t) (kMaxRows * kCols) * sizeof(float)));

    struct LruEntry {
        int key = 0;
        cudaGraphExec_t exec = nullptr;
    };
    std::list<LruEntry> lru;
    std::unordered_map<int, std::list<LruEntry>::iterator> index;
    int live_handles = 0;
    int evictions = 0;
    int captures = 0;

    auto get_or_capture = [&](int rows) -> cudaGraphExec_t {
        auto it = index.find(rows);
        if (it != index.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return it->second->exec;
        }
        while (lru.size() >= kCacheCap) {
            LruEntry victim = lru.back();
            lru.pop_back();
            index.erase(victim.key);
            if (victim.exec != nullptr) {
                cudaGraphExecDestroy(victim.exec);
                --live_handles;
                ++evictions;
            }
        }
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return nullptr;
        gdn_l2_norm(d_buf, rows, kCols, 1e-6f, st);
        gdn_beta_gate(d_buf, rows, st);
        if (cudaStreamEndCapture(st, &g) != cudaSuccess || g == nullptr) return nullptr;
        const cudaError_t ie = cudaGraphInstantiateWithFlags(&ex, g, 0);
        cudaGraphDestroy(g);
        if (ie != cudaSuccess || ex == nullptr) return nullptr;
        if (cudaGraphUpload(ex, st) != cudaSuccess) {
            cudaGraphExecDestroy(ex);
            return nullptr;
        }
        ++live_handles;
        ++captures;
        lru.push_front(LruEntry{rows, ex});
        index[rows] = lru.begin();
        return ex;
    };

    const int schedule[12] = {1, 2, 3, 4, 5, 6, 2, 7, 8, 1, 4, 8};
    for (int step = 0; step < 12; ++step) {
        const int rows = schedule[step];
        std::vector<float> h_in((size_t) (rows * kCols), 0.5f + 0.1f * (float) step);
        CHECK_CUDA(cudaMemcpyAsync(d_buf, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        cudaGraphExec_t ex = get_or_capture(rows);
        TEST_ASSERT(ex != nullptr, "LRU get_or_capture returned null cudaGraphExec_t");
        TEST_ASSERT(live_handles <= (int) kCacheCap, "LRU cache exceeded max live cudaGraphExec_t cap");
        CHECK_CUDA(cudaGraphLaunch(ex, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaGetLastError());

        std::vector<float> h_out((size_t) (rows * kCols));
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_buf, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : h_out) {
            TEST_ASSERT(std::isfinite(v), "Non-finite output after LRU graph eviction/replay");
        }
    }

    TEST_ASSERT(evictions >= 7, "LRU schedule did not trigger expected graph evictions");

    // Clean teardown -> 0 leaked handles
    for (auto& e : lru) {
        if (e.exec != nullptr) {
            CHECK_CUDA(cudaGraphExecDestroy(e.exec));
            --live_handles;
        }
    }
    lru.clear();
    index.clear();
    TEST_ASSERT(live_handles == 0, "Leaked cudaGraphExec_t handles at teardown");

    std::printf("  [GRAPH-2] bounded LRU eviction PASS (captures=%d evictions=%d live_after_teardown=%d)\n",
                captures, evictions, live_handles);
    cudaFree(d_buf);
    return 0;
}

int test_uniform_vs_mixed_priority_graphs() {
    // Verify L362/L364: uniform-priority graph instantiates cleanly WITHOUT cudaGraphInstantiateFlagUseNodePriority,
    // while mixed-priority fork-join graph instantiates WITH cudaGraphInstantiateFlagUseNodePriority and replays bit-exact.
    using namespace strata::kernels;
    int least_prio = 0, greatest_prio = 0;
    CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));

    cudaStream_t s_low = nullptr, s_high = nullptr;
    CHECK_CUDA(cudaStreamCreateWithPriority(&s_low, cudaStreamNonBlocking, least_prio));
    CHECK_CUDA(cudaStreamCreateWithPriority(&s_high, cudaStreamNonBlocking, greatest_prio));

    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    constexpr int64_t kRows = 4, kCols = 128;
    float *d_a = nullptr, *d_b = nullptr, *d_ref_a = nullptr, *d_ref_b = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_a, (size_t) (kRows * kCols) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_b, (size_t) (kRows * kCols) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_ref_a, (size_t) (kRows * kCols) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_ref_b, (size_t) (kRows * kCols) * sizeof(float)));

    std::vector<float> h_init((size_t) (kRows * kCols));
    for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = 0.02f * (float) ((i % 31) + 1);

    // 1. Uniform-priority capture (flags = 0)
    cudaGraph_t g_uni = nullptr;
    cudaGraphExec_t ex_uni = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s_low, cudaStreamCaptureModeThreadLocal));
    gdn_l2_norm(d_a, kRows, kCols, 1e-6f, s_low);
    CHECK_CUDA(cudaStreamEndCapture(s_low, &g_uni));
    CHECK_CUDA(cudaGraphInstantiateWithFlags(&ex_uni, g_uni, 0));
    CHECK_CUDA(cudaGraphDestroy(g_uni));
    CHECK_CUDA(cudaGraphUpload(ex_uni, s_low));
    CHECK_CUDA(cudaStreamSynchronize(s_low));

    // 2. Mixed-priority fork-join capture (flags = cudaGraphInstantiateFlagUseNodePriority)
    cudaGraph_t g_mix = nullptr;
    cudaGraphExec_t ex_mix = nullptr;
    const unsigned long long mix_flags = (least_prio != greatest_prio)
                                         ? (unsigned long long) cudaGraphInstantiateFlagUseNodePriority
                                         : 0ull;
    CHECK_CUDA(cudaStreamBeginCapture(s_low, cudaStreamCaptureModeThreadLocal));
    CHECK_CUDA(cudaEventRecord(ev_fork, s_low));
    CHECK_CUDA(cudaStreamWaitEvent(s_high, ev_fork, 0));
    gdn_l2_norm(d_a, kRows, kCols, 1e-6f, s_low);
    gdn_l2_norm(d_b, kRows, kCols, 1e-6f, s_high);
    CHECK_CUDA(cudaEventRecord(ev_join, s_high));
    CHECK_CUDA(cudaStreamWaitEvent(s_low, ev_join, 0));
    gdn_beta_gate(d_b, kRows * kCols, s_low);
    CHECK_CUDA(cudaStreamEndCapture(s_low, &g_mix));
    CHECK_CUDA(cudaGraphInstantiateWithFlags(&ex_mix, g_mix, mix_flags));
    CHECK_CUDA(cudaGraphDestroy(g_mix));
    CHECK_CUDA(cudaGraphUpload(ex_mix, s_low));
    CHECK_CUDA(cudaStreamSynchronize(s_low));

    // Replay & verify bit-exact parity against eager execution
    CHECK_CUDA(cudaMemcpyAsync(d_a, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, s_low));
    CHECK_CUDA(cudaMemcpyAsync(d_b, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, s_low));
    CHECK_CUDA(cudaMemcpyAsync(d_ref_a, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, s_low));
    CHECK_CUDA(cudaMemcpyAsync(d_ref_b, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, s_low));

    CHECK_CUDA(cudaGraphLaunch(ex_mix, s_low));
    gdn_l2_norm(d_ref_a, kRows, kCols, 1e-6f, s_low);
    gdn_l2_norm(d_ref_b, kRows, kCols, 1e-6f, s_low);
    gdn_beta_gate(d_ref_b, kRows * kCols, s_low);
    CHECK_CUDA(cudaStreamSynchronize(s_low));

    std::vector<float> got_a(h_init.size()), got_b(h_init.size()), ref_a(h_init.size()), ref_b(h_init.size());
    CHECK_CUDA(cudaMemcpy(got_a.data(), d_a, got_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_b.data(), d_b, got_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref_a.data(), d_ref_a, ref_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref_b.data(), d_ref_b, ref_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    TEST_ASSERT(got_a == ref_a && got_b == ref_b, "Mixed-priority graph replay diverged from eager reference");

    CHECK_CUDA(cudaGraphExecDestroy(ex_uni));
    CHECK_CUDA(cudaGraphExecDestroy(ex_mix));
    CHECK_CUDA(cudaEventDestroy(ev_fork));
    CHECK_CUDA(cudaEventDestroy(ev_join));
    CHECK_CUDA(cudaStreamDestroy(s_low));
    CHECK_CUDA(cudaStreamDestroy(s_high));
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_ref_a);
    cudaFree(d_ref_b);

    std::printf("  [GRAPH-3] uniform vs mixed stream priority capture/upload/replay PASS (prio=[%d..%d])\n",
                greatest_prio, least_prio);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    bool stock_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode=stock") == 0) stock_mode = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIPPED: no CUDA device available\n");
        return 77;
    }
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));

    std::printf("=== CUDA Graph Tier 0 Suite (mode=%s dev=%s cc=%d.%d) ===\n",
                stock_mode ? "stock" : "baseline", prop.name, prop.major, prop.minor);

    if (test_graph_key_collapse_and_shape_switch(stock_mode, st) != 0) return 1;
    if (test_lru_eviction_and_zero_handle_leaks(st) != 0) return 1;
    if (test_uniform_vs_mixed_priority_graphs() != 0) return 1;

    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("=== CUDA Graph Tier 0 PASS (%d assertions) ===\n", g_assertions);
    return 0;
}
