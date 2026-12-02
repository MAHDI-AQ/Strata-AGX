// White-box Tier 0 test for P0-3 (Verifier CUDA graph upload/sync error propagation):
// Verifies recoverable cudaErrorMemoryAllocation triggers bounded graph eviction + retry/fallback,
// while fatal non-OOM CUDA errors (InvalidValue, IllegalAddress, LaunchFailure) on cudaGraphUpload
// or cudaStreamSynchronize destroy the un-uploaded cudaGraphExec_t handle (0 leaks) and propagate false.
#include "strata/core/verify.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::core::Verifier;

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

struct HookRule {
    int trigger_call = -1;     // -1: every call; >0: exact 1-based call index
    cudaError_t upload_err = cudaSuccess;
    cudaError_t sync_err = cudaSuccess;
} g_rule;

void test_upload_hook(int call_index, const char* /*site*/, cudaError_t& upload_err, cudaError_t& sync_err) {
    if (g_rule.trigger_call < 0 || call_index == g_rule.trigger_call) {
        upload_err = g_rule.upload_err;
        sync_err = g_rule.sync_err;
    }
}

cudaGraph_t make_synthetic_memset_graph(cudaStream_t cs, uint32_t* d_buf, uint32_t val, size_t count) {
    cudaGraph_t g = nullptr;
    require_cuda(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
    require_cuda(cudaMemsetAsync(d_buf, (int) (val & 0xFFu), count * sizeof(uint32_t), cs), "captured memset");
    require_cuda(cudaStreamEndCapture(cs, &g), "end capture");
    require(g != nullptr, "captured graph non-null");
    return g;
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
    require_cuda(cudaSetDevice(0), "cudaSetDevice(0)");

    if (stock_q3s) {
        require(Verifier::graph_key_collapse_on(), "STRATA_GRAPH_KEY_COLLAPSE=1 active in stock-q3-s mode");
        require(Verifier::graph_s_tiers_on(), "STRATA_GRAPH_S_TIERS=1 active in stock-q3-s mode");
    }

    cudaStream_t cap_stream = nullptr;
    require_cuda(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking), "create capture stream");
    uint32_t* d_buf = nullptr;
    constexpr size_t kElems = 64;   // sanitizer-bounded <= 256
    require_cuda(cudaMalloc((void**) &d_buf, kElems * sizeof(uint32_t)), "alloc d_buf");

    Verifier::set_test_graph_upload_hook(nullptr);
    Verifier::reset_upload_error_stats();
    const int64_t baseline_execs = Verifier::upload_error_stats().live_execs;

    {
        Verifier ver;
        std::string err;
        require(ver.test_init_minimal(0, 8, err), ("test_init_minimal: " + err).c_str());

        // 1. Happy-path capture + real GPU replay verification:
        {
            cudaGraph_t g_w2 = make_synthetic_memset_graph(cap_stream, d_buf, 0x5Au, kElems);
            require(ver.test_capture_window_graph(2, g_w2, err), ("happy window T=2: " + err).c_str());
            cudaGraphDestroy(g_w2);
            require(ver.test_window_exec(2) != nullptr, "window T=2 exec populated");

            require_cuda(cudaGraphLaunch(ver.test_window_exec(2), cap_stream), "launch captured window T=2");
            require_cuda(cudaStreamSynchronize(cap_stream), "sync captured window T=2");
            std::vector<uint8_t> host_bytes(kElems * sizeof(uint32_t), 0);
            require_cuda(cudaMemcpy(host_bytes.data(), d_buf, host_bytes.size(), cudaMemcpyDeviceToHost), "readback");
            for (uint8_t b : host_bytes) require(b == 0x5Au, "captured graph replay byte-exact");

            cudaGraph_t g_b0 = make_synthetic_memset_graph(cap_stream, d_buf, 0x11u, kElems);
            require(ver.test_capture_batch_graph(0, /*use_stamp=*/10, g_b0, err), ("happy batch 0: " + err).c_str());
            cudaGraphDestroy(g_b0);

            cudaGraph_t g_b1 = make_synthetic_memset_graph(cap_stream, d_buf, 0x22u, kElems);
            require(ver.test_capture_batch_graph(1, /*use_stamp=*/20, g_b1, err), ("happy batch 1: " + err).c_str());
            cudaGraphDestroy(g_b1);
            require(ver.test_batch_exec(0) != nullptr && ver.test_batch_exec(1) != nullptr, "both batch graphs live");
        }

        // 2. Recoverable VRAM OOM (cudaErrorMemoryAllocation) triggers bounded eviction + retry:
        {
            g_rule = {/*trigger_call=*/1, cudaErrorMemoryAllocation, cudaSuccess};
            Verifier::set_test_graph_upload_hook(&test_upload_hook);

            cudaGraph_t g_b2 = make_synthetic_memset_graph(cap_stream, d_buf, 0x33u, kElems);
            require(ver.test_capture_batch_graph(2, /*use_stamp=*/30, g_b2, err),
                    ("OOM eviction retry batch 2 failed: " + err).c_str());
            cudaGraphDestroy(g_b2);

            Verifier::set_test_graph_upload_hook(nullptr);
            require(ver.test_batch_exec(2) != nullptr, "retried batch 2 exec live after OOM eviction");
            require(ver.test_batch_exec(0) == nullptr, "oldest LRU batch 0 evicted on OOM");
            require(Verifier::upload_error_stats().oom_recoveries >= 1, "oom_recoveries > 0");
            require_cuda(cudaGetLastError(), "sticky CUDA error clean after OOM recovery");
        }

        // 3. Persistent OOM on empty batch LRU fails cleanly with last_capture_oom() == true and 0 handle leaks:
        {
            std::string drop_err;
            ver.invalidate_graphs();
            require(Verifier::upload_error_stats().live_execs == baseline_execs, "0 live execs after invalidate");

            g_rule = {/*trigger_call=*/-1, cudaErrorMemoryAllocation, cudaSuccess};
            Verifier::set_test_graph_upload_hook(&test_upload_hook);
            cudaGraph_t g_oom = make_synthetic_memset_graph(cap_stream, d_buf, 0x44u, kElems);
            err.clear();
            require(!ver.test_capture_batch_graph(7, /*use_stamp=*/40, g_oom, err),
                    "persistent batch OOM returns false");
            cudaGraphDestroy(g_oom);
            Verifier::set_test_graph_upload_hook(nullptr);

            require(ver.last_capture_oom(), "persistent batch OOM marks capture_oom_ == true");
            require(ver.test_batch_exec(7) == nullptr, "failed OOM batch exec destroyed");
            require(Verifier::upload_error_stats().live_execs == baseline_execs, "0 leaked execs on persistent OOM");
        }

        // 4. Fatal non-OOM CUDA errors on BOTH cudaGraphUpload AND cudaStreamSynchronize across
        //    window capture, commit capture, and batch upload_evicting MUST NEVER be swallowed:
        const cudaError_t fatals[] = {
            cudaErrorInvalidValue,
            cudaErrorIllegalAddress,
            cudaErrorLaunchFailure,
        };
        for (cudaError_t fe : fatals) {
            for (bool on_sync : {false, true}) {
                const uint64_t before_fatal = Verifier::upload_error_stats().fatal_propagations;
                g_rule = {/*trigger_call=*/-1, on_sync ? cudaSuccess : fe, on_sync ? fe : cudaSuccess};
                Verifier::set_test_graph_upload_hook(&test_upload_hook);

                // (a) Window graph capture:
                cudaGraph_t gw = make_synthetic_memset_graph(cap_stream, d_buf, 0x61u, kElems);
                err.clear();
                require(!ver.test_capture_window_graph(4, gw, err), "fatal window upload/sync propagates false");
                cudaGraphDestroy(gw);
                require(ver.test_window_exec(4) == nullptr, "fatal window exec destroyed and nulled");
                require(err.find(cudaGetErrorString(fe)) != std::string::npos, "window err carries CUDA error string");

                // (b) Commit graph capture:
                cudaGraph_t gc = make_synthetic_memset_graph(cap_stream, d_buf, 0x62u, kElems);
                err.clear();
                require(!ver.test_capture_commit_graph(gc, err), "fatal commit upload/sync propagates false");
                cudaGraphDestroy(gc);
                require(ver.test_commit_exec() == nullptr, "fatal commit exec destroyed and nulled");
                require(err.find(cudaGetErrorString(fe)) != std::string::npos, "commit err carries CUDA error string");

                // (c) Batch upload_evicting:
                cudaGraph_t gb = make_synthetic_memset_graph(cap_stream, d_buf, 0x63u, kElems);
                err.clear();
                require(!ver.test_capture_batch_graph(5, 50, gb, err), "fatal batch upload/sync propagates false");
                cudaGraphDestroy(gb);
                require(!ver.last_capture_oom(), "fatal error is NOT misclassified as OOM");
                require(ver.test_batch_exec(5) == nullptr, "fatal batch exec destroyed and nulled");
                require(err.find(cudaGetErrorString(fe)) != std::string::npos, "batch err carries CUDA error string");

                Verifier::set_test_graph_upload_hook(nullptr);
                const auto st_now = Verifier::upload_error_stats();
                require(st_now.fatal_propagations == before_fatal + 3, "all 3 fatal propagations counted");
                require(st_now.live_execs == baseline_execs, "0 leaked cudaGraphExec_t handles after fatal errors");
            }
        }
    }

    const auto final_stats = Verifier::upload_error_stats();
    require(final_stats.live_execs == baseline_execs, "0 leaked cudaGraphExec_t handles after Verifier destructor");
    require(final_stats.oom_recoveries > 0, "OOM recovery branch reachability > 0");
    require(final_stats.fatal_propagations >= 18, "fatal propagation branch reachability >= 18");

    require_cuda(cudaFree(d_buf), "free d_buf");
    require_cuda(cudaStreamDestroy(cap_stream), "destroy capture stream");
    require_cuda(cudaGetLastError(), "clean CUDA state at exit");

    std::printf("PASS: verify_graph_upload_error_test (%d checks, oom_recoveries=%llu, fatal_propagations=%llu, stock_q3s=%d)\n",
                g_checks,
                (unsigned long long) final_stats.oom_recoveries,
                (unsigned long long) final_stats.fatal_propagations,
                stock_q3s ? 1 : 0);
    return 0;
}
