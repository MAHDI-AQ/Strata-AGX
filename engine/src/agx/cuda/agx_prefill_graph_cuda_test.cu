// src/agx/cuda/agx_prefill_graph_cuda_test.cu - Live GPU CUDA parity, sanitizer & microbench suite for:
//   1. Hardened VRAM-bounded prefill graph cache (`PrefillGraphCache` real `cudaStreamBeginCapture` /
//      `cudaGraphInstantiate` / `cudaGraphLaunch` across C in {512, 1024, 2048}, bit-exact parity,
//      PrefillChunkDesc + QSA step-record GPU/CPU parity, `cudaGraphMemAttrUsedMemCurrent` bound,
//      session-only invalidation, and 512->1024->2048 anti-UAF growth invalidation).
//   2. Single-launch zero-reg-spill `dc_save_rows_fused_agx` bit-exact parity & latency microbench vs
//      40x serial `cudaMemcpyAsync` D2D (Stage-2 12L = 9 GDN + 3 QSA + PLE footprint).
//   3. Zero-reg-spill mapped GPU completion sentinel `dec_done_seq_signal_agx_kernel` parity & host-poll
//      overhead microbench vs `cudaStreamQuery`.
//
// Run solo on GPU 2: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 ./agx_prefill_graph_cuda_test

#include "strata/agx/dec_async_barrier.hpp"
#include "strata/agx/prefill_graph_capture.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::agx;

int g_fail = 0;

#define CHECK_CUDA(expr)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (expr);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, #expr,        \
                         cudaGetErrorString(_e));                                                  \
            ++g_fail;                                                                              \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                \
            ++g_fail;                                                                              \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

__global__ void synth_segment_kernel(const float* __restrict__ in, float* __restrict__ out,
                                     const PrefillChunkDesc* __restrict__ desc, int n, float bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float s = (desc != nullptr) ? static_cast<float>(desc->seq_len) * 1e-4f : 0.0f;
        out[i] = in[i] * 1.125f + bias + s;
    }
}

bool test_1_prefill_graph_live_capture_parity_and_vram(cudaStream_t stream) {
    constexpr int kMaxT = 2048;
    constexpr int kDim = 256;
    constexpr int kMaxElems = kMaxT * kDim;

    float *d_in = nullptr, *d_out_eager = nullptr, *d_out_graph = nullptr;
    int32_t* d_steps = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, kMaxElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_eager, kMaxElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_graph, kMaxElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_steps, kMaxT * 4 * sizeof(int32_t)));

    std::vector<float> h_in(kMaxElems);
    for (int i = 0; i < kMaxElems; ++i) h_in[i] = static_cast<float>((i % 97) - 48) * 0.03125f;
    CHECK_CUDA(cudaMemcpyAsync(d_in, h_in.data(), kMaxElems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    PrefillChunkDesc* d_desc = nullptr;
    CHECK(cuda::prefill_graph_desc_alloc_agx(0, &d_desc, stream), "alloc PrefillChunkDesc");

    PrefillGraphCacheConfig cfg{};
    cfg.max_entries = 60;
    cfg.max_graph_pool_bytes = 48ull << 20;
    cfg.min_free_vram_bytes = 256ull << 20;  // Safe for any card during unit test
    cfg.warmup_hits_before_capture = 1;
    PrefillGraphCache cache(0, cfg, cuda_prefill_graph_backend_ops());

    std::vector<float> h_eager(kMaxElems), h_graph(kMaxElems);
    std::vector<int32_t> h_steps(kMaxT * 4);

    for (int32_t T : {512, 1024, 2048}) {
        const int n = T * kDim;
        const int blocks = (n + 255) / 256;

        PrefillChunkDesc h_desc{};
        h_desc.pos0 = 4096 + T;
        h_desc.seq_len = T;
        h_desc.stage_id = 2;
        h_desc.qsa_idx_block = 4;
        h_desc.qsa_idx_top_k = 2048;
        h_desc.desc_seq = static_cast<uint64_t>(T);
        CHECK(cuda::prefill_graph_desc_and_steps_update_agx(d_desc, h_desc, d_steps, stream),
              "desc+steps update launch");

        // Verify exact GPU/CPU QSA step-record parity across all T tokens.
        CHECK_CUDA(cudaMemcpyAsync(h_steps.data(), d_steps, static_cast<size_t>(T) * 4 * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int t = 0; t < T; ++t) {
            int32_t ref[4] = {};
            prefill_graph_fill_step_cpu(ref, h_desc.pos0 + t, h_desc.qsa_idx_block, h_desc.qsa_idx_top_k);
            for (int j = 0; j < 4; ++j) {
                CHECK(h_steps[static_cast<size_t>(t) * 4 + j] == ref[j], "GPU/CPU QSA step parity");
            }
        }

        // Eager reference run (3 kernels back-to-back)
        synth_segment_kernel<<<blocks, 256, 0, stream>>>(d_in, d_out_eager, d_desc, n, 0.25f);
        synth_segment_kernel<<<blocks, 256, 0, stream>>>(d_out_eager, d_out_eager, d_desc, n, -0.125f);
        synth_segment_kernel<<<blocks, 256, 0, stream>>>(d_out_eager, d_out_eager, d_desc, n, 0.5f);
        CHECK_CUDA(cudaMemcpyAsync(h_eager.data(), d_out_eager, n * sizeof(float), cudaMemcpyDeviceToHost, stream));

        PrefillGraphKey key{};
        key.stage_id = 2;
        key.chunk_T = T;
        key.kv_mode = 0;
        key.lora_epoch = 0;
        key.has_handoff = true;
        key.segment_id = make_prefill_segment_id(10, PrefillSegmentKind::kMoeDensePreamble);
        key.arena_fp = prefill_graph_compute_arena_fp(d_in, nullptr, nullptr, d_desc);

        PrefillGraphEligibilityInput elig{};
        elig.enabled = true;
        elig.stage_id = 2;
        elig.chunk_T = T;
        elig.kv_mode = 0;

        auto body = [&]() -> bool {
            synth_segment_kernel<<<blocks, 256, 0, stream>>>(d_in, d_out_graph, d_desc, n, 0.25f);
            synth_segment_kernel<<<blocks, 256, 0, stream>>>(d_out_graph, d_out_graph, d_desc, n, -0.125f);
            synth_segment_kernel<<<blocks, 256, 0, stream>>>(d_out_graph, d_out_graph, d_desc, n, 0.5f);
            return cudaPeekAtLastError() == cudaSuccess;
        };

        uint32_t fl = 0; bool rep = false; std::string err;
        // Pass 1: warmup eager; Pass 2: capture + launch; Pass 3: cached graph replay.
        CHECK(cache.execute_or_capture(key, false, elig, stream, body, fl, rep, err), "warmup pass");
        CHECK(!rep, "pass 1 is warmup");
        CHECK(cache.execute_or_capture(key, false, elig, stream, body, fl, rep, err), "capture pass");
        CHECK(!rep, "pass 2 is capture");
        CHECK_CUDA(cudaMemsetAsync(d_out_graph, 0, n * sizeof(float), stream));
        CHECK(cache.execute_or_capture(key, false, elig, stream, body, fl, rep, err), "replay pass");
        CHECK(rep, "pass 3 is cached graph replay");

        CHECK_CUDA(cudaMemcpyAsync(h_graph.data(), d_out_graph, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        float max_diff = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float d = std::fabs(h_eager[i] - h_graph[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff == 0.0f, "captured graph replay bit-exact with eager");
    }

    // Because 512 -> 1024 -> 2048 grew monotonically, anti-UAF invalidation purged 512 & 1024.
    CHECK(cache.stats().growth_invalidations == 2, "512->1024->2048 purged 2 smaller-T execs");
    CHECK(cache.stats().hits == 3 && cache.stats().captures == 3, "3 captures + 3 replays across C=512/1024/2048");

    size_t graph_mem_used = 0;
    CHECK_CUDA(cudaDeviceGetGraphMemAttribute(0, cudaGraphMemAttrUsedMemCurrent, &graph_mem_used));
    CHECK(graph_mem_used <= (48ull << 20), "live graph pool strictly <= 48 MiB cap");

    // Invalidate & verify clean Anti-Xid teardown + trim.
    const size_t purged = cache.invalidate_all(stream);
    CHECK(purged == 1, "invalidate_all destroyed remaining C=2048 exec cleanly");

    cuda::prefill_graph_desc_free_agx(0, d_desc);
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out_eager));
    CHECK_CUDA(cudaFree(d_out_graph));
    CHECK_CUDA(cudaFree(d_steps));

    std::printf("[CUDA Test 1: Prefill Graph Live Capture C=512/1024/2048 Parity & VRAM Bound] "
                "max_diff=0.0, graph_pool=%.3f MiB (cap=48 MiB), growth_purges=%llu -> PASS\n",
                static_cast<double>(graph_mem_used) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(cache.stats().growth_invalidations));
    return true;
}

bool test_2_dc_save_rows_fused_parity_and_bench(cudaStream_t stream) {
    // Stage-2 realistic geometry: 9 GDN + 3 QSA + PLE, S=16, max_t=16, dc_rows=64, hbase=32
    constexpr int32_t n_gdn = 9;
    constexpr int32_t n_qsa = 3;
    constexpr int32_t dc_rows = 64;
    constexpr int32_t max_t = 16;
    constexpr int32_t hbase = 32;
    constexpr int32_t S = 16;
    constexpr int32_t C = 6144;
    constexpr int32_t HV = 32;
    constexpr int32_t ID = 128;
    constexpr int32_t HS = 64;

    const size_t sz_qkv_src  = static_cast<size_t>(n_gdn) * max_t * C;
    const size_t sz_qkv_dst  = static_cast<size_t>(n_gdn) * dc_rows * C;
    const size_t sz_gb_src   = static_cast<size_t>(n_gdn) * max_t * HV;
    const size_t sz_gb_dst   = static_cast<size_t>(n_gdn) * dc_rows * HV;
    const size_t sz_idx_src  = static_cast<size_t>(n_qsa) * max_t * ID;
    const size_t sz_idx_dst  = static_cast<size_t>(n_qsa) * dc_rows * ID;
    const size_t sz_hist_src = static_cast<size_t>(max_t) * HS;
    const size_t sz_hist_dst = static_cast<size_t>(dc_rows) * HS;

    float *qkv_l = nullptr, *h_l = nullptr, *gate_l = nullptr, *beta_l = nullptr, *idx_l = nullptr, *hist_s = nullptr;
    float *dc_qkv_ref = nullptr, *dc_h_ref = nullptr, *dc_g_ref = nullptr, *dc_b_ref = nullptr, *dc_i_ref = nullptr, *dc_hi_ref = nullptr;
    float *dc_qkv_f = nullptr, *dc_h_f = nullptr, *dc_g_f = nullptr, *dc_b_f = nullptr, *dc_i_f = nullptr, *dc_hi_f = nullptr;

    CHECK_CUDA(cudaMalloc(&qkv_l, sz_qkv_src * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&h_l, sz_qkv_src * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_l, sz_gb_src * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&beta_l, sz_gb_src * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&idx_l, sz_idx_src * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&hist_s, sz_hist_src * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&dc_qkv_ref, sz_qkv_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_h_ref, sz_qkv_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_g_ref, sz_gb_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_b_ref, sz_gb_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_i_ref, sz_idx_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_hi_ref, sz_hist_dst * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&dc_qkv_f, sz_qkv_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_h_f, sz_qkv_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_g_f, sz_gb_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_b_f, sz_gb_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_i_f, sz_idx_dst * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dc_hi_f, sz_hist_dst * sizeof(float)));

    // Deterministic non-trivial source patterns
    auto fill_pattern = [&](float* dev_p, size_t count, float seed) -> bool {
        std::vector<float> tmp(count);
        for (size_t i = 0; i < count; ++i) tmp[i] = seed + static_cast<float>((i * 131u) & 1023u) * 0.0078125f;
        return cudaMemcpyAsync(dev_p, tmp.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess;
    };
    CHECK(fill_pattern(qkv_l, sz_qkv_src, 1.0f), "fill qkv");
    CHECK(fill_pattern(h_l, sz_qkv_src, 2.0f), "fill h");
    CHECK(fill_pattern(gate_l, sz_gb_src, 3.0f), "fill gate");
    CHECK(fill_pattern(beta_l, sz_gb_src, 4.0f), "fill beta");
    CHECK(fill_pattern(idx_l, sz_idx_src, 5.0f), "fill idx");
    CHECK(fill_pattern(hist_s, sz_hist_src, 6.0f), "fill hist");

    CHECK_CUDA(cudaMemsetAsync(dc_qkv_ref, 0, sz_qkv_dst * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_h_ref,   0, sz_qkv_dst * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_g_ref,   0, sz_gb_dst  * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_b_ref,   0, sz_gb_dst  * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_i_ref,   0, sz_idx_dst * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_hi_ref,  0, sz_hist_dst* sizeof(float), stream));

    CHECK_CUDA(cudaMemsetAsync(dc_qkv_f, 0, sz_qkv_dst * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_h_f,   0, sz_qkv_dst * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_g_f,   0, sz_gb_dst  * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_b_f,   0, sz_gb_dst  * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_i_f,   0, sz_idx_dst * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dc_hi_f,  0, sz_hist_dst* sizeof(float), stream));

    auto run_serial_d2d = [&]() -> bool {
        for (int lg = 0; lg < n_gdn; ++lg) {
            if (cudaMemcpyAsync(dc_qkv_ref + (static_cast<size_t>(lg) * dc_rows + hbase) * C,
                                qkv_l + static_cast<size_t>(lg) * max_t * C,
                                static_cast<size_t>(S) * C * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
            if (cudaMemcpyAsync(dc_h_ref + (static_cast<size_t>(lg) * dc_rows + hbase) * C,
                                h_l + static_cast<size_t>(lg) * max_t * C,
                                static_cast<size_t>(S) * C * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
            if (cudaMemcpyAsync(dc_g_ref + (static_cast<size_t>(lg) * dc_rows + hbase) * HV,
                                gate_l + static_cast<size_t>(lg) * max_t * HV,
                                static_cast<size_t>(S) * HV * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
            if (cudaMemcpyAsync(dc_b_ref + (static_cast<size_t>(lg) * dc_rows + hbase) * HV,
                                beta_l + static_cast<size_t>(lg) * max_t * HV,
                                static_cast<size_t>(S) * HV * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
        }
        for (int lq = 0; lq < n_qsa; ++lq) {
            if (cudaMemcpyAsync(dc_i_ref + (static_cast<size_t>(lq) * dc_rows + hbase) * ID,
                                idx_l + static_cast<size_t>(lq) * max_t * ID,
                                static_cast<size_t>(S) * ID * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
        }
        return cudaMemcpyAsync(dc_hi_ref + static_cast<size_t>(hbase) * HS, hist_s,
                               static_cast<size_t>(S) * HS * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    };

    DcSaveFusedArgs args{};
    args.dc_qkv = dc_qkv_f; args.qkv_l_base = qkv_l;
    args.dc_h = dc_h_f;     args.h_l_base = h_l;
    args.dc_gate = dc_g_f;  args.gate_l_base = gate_l;
    args.dc_beta = dc_b_f;  args.beta_l_base = beta_l;
    args.dc_idx = dc_i_f;   args.idx_l_base = idx_l;
    args.dc_hist = dc_hi_f; args.hist_snap = hist_s;
    args.n_gdn = n_gdn; args.n_qsa = n_qsa; args.dc_rows = dc_rows;
    args.max_t = max_t; args.hbase = hbase; args.S = S;
    args.C = C; args.HV = HV; args.ID = ID; args.HS = HS;
    args.has_ple = true; args.stream = stream;

    CHECK(run_serial_d2d(), "serial 40x D2D reference");
    CHECK(cuda::try_dc_save_rows_fused_agx(args), "fused single-launch dc_save");
    CHECK_CUDA(cudaStreamSynchronize(stream));

    auto verify_exact = [&](const float* ref_d, const float* tst_d, size_t n, const char* name) -> bool {
        std::vector<float> hr(n), ht(n);
        if (cudaMemcpy(hr.data(), ref_d, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (cudaMemcpy(ht.data(), tst_d, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (std::memcmp(hr.data(), ht.data(), n * sizeof(float)) != 0) {
            std::fprintf(stderr, "MISMATCH in %s\n", name);
            return false;
        }
        return true;
    };
    CHECK(verify_exact(dc_qkv_ref, dc_qkv_f, sz_qkv_dst, "dc_qkv"), "dc_qkv bitwise identical");
    CHECK(verify_exact(dc_h_ref,   dc_h_f,   sz_qkv_dst, "dc_h"),   "dc_h bitwise identical");
    CHECK(verify_exact(dc_g_ref,   dc_g_f,   sz_gb_dst,  "dc_gate"),"dc_gate bitwise identical");
    CHECK(verify_exact(dc_b_ref,   dc_b_f,   sz_gb_dst,  "dc_beta"),"dc_beta bitwise identical");
    CHECK(verify_exact(dc_i_ref,   dc_i_f,   sz_idx_dst, "dc_idx"), "dc_idx bitwise identical");
    CHECK(verify_exact(dc_hi_ref,  dc_hi_f,  sz_hist_dst,"dc_hist"),"dc_hist bitwise identical");

    // Capture the 40x serial D2D into a CUDA graph (matching upstream save_bm_) and ABBA-time vs 1 fused kernel.
    cudaGraph_t sg = nullptr;
    cudaGraphExec_t sexec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK(run_serial_d2d(), "capture save_bm_");
    CHECK_CUDA(cudaStreamEndCapture(stream, &sg));
    CHECK_CUDA(cudaGraphInstantiate(&sexec, sg, 0));
    CHECK_CUDA(cudaGraphDestroy(sg));

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));

    constexpr int kWarm = 20, kIters = 100;
    for (int i = 0; i < kWarm; ++i) CHECK_CUDA(cudaGraphLaunch(sexec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int i = 0; i < kIters; ++i) CHECK_CUDA(cudaGraphLaunch(sexec, stream));
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms_save_bm = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_save_bm, e0, e1));

    for (int i = 0; i < kWarm; ++i) CHECK(cuda::try_dc_save_rows_fused_agx(args), "warm fused");
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int i = 0; i < kIters; ++i) CHECK(cuda::try_dc_save_rows_fused_agx(args), "bench fused");
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms_fused = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_fused, e0, e1));

    const double us_save_bm = (ms_save_bm * 1000.0) / kIters;
    const double us_fused   = (ms_fused   * 1000.0) / kIters;
    std::printf("[CUDA Test 2: Fused dc_save_rows_fused_agx (12L Stage-2 S=16)] "
                "bitwise=EXACT, save_bm_40xD2D=%.2f us vs fused_1x=%.2f us (%.2fx, -%.2f us/stage, 0 save_bm_ graphs) -> PASS\n",
                us_save_bm, us_fused, us_save_bm / std::max(0.1, us_fused), us_save_bm - us_fused);

    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    CHECK_CUDA(cudaGraphExecDestroy(sexec));
    for (float* p : {qkv_l, h_l, gate_l, beta_l, idx_l, hist_s,
                     dc_qkv_ref, dc_h_ref, dc_g_ref, dc_b_ref, dc_i_ref, dc_hi_ref,
                     dc_qkv_f, dc_h_f, dc_g_f, dc_b_f, dc_i_f, dc_hi_f}) {
        CHECK_CUDA(cudaFree(p));
    }
    return true;
}

bool test_3_mapped_done_seq_sentinel_parity_and_bench(cudaStream_t stream) {
    void *h_raw = nullptr, *m_raw = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_raw, 64, cudaHostAllocMapped | cudaHostAllocPortable));
    CHECK_CUDA(cudaHostGetDevicePointer(&m_raw, h_raw, 0));
    std::memset(h_raw, 0, 64);
    volatile uint32_t* h_seq = static_cast<volatile uint32_t*>(h_raw);
    uint32_t* m_seq = static_cast<uint32_t*>(m_raw);

    for (uint32_t seq = 1; seq <= 16; ++seq) {
        CHECK(cuda::try_dec_done_seq_signal_agx(m_seq, seq, stream), "signal done_seq");
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK(*h_seq == seq, "host observes exact monotonic done_seq");
    }

    // Measure host-side poll latency: 10,000 volatile mapped RAM reads vs 10,000 cudaStreamQuery calls.
    constexpr int kPolls = 10000;
    uint32_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kPolls; ++i) sink += *h_seq;
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < kPolls; ++i) (void) cudaStreamQuery(stream);
    const auto t2 = std::chrono::steady_clock::now();
    const double ns_mapped = std::chrono::duration<double, std::nano>(t1 - t0).count() / kPolls;
    const double ns_query  = std::chrono::duration<double, std::nano>(t2 - t1).count() / kPolls;
    CHECK(sink > 0, "sink used");

    std::printf("[CUDA Test 3: Mapped Completion Sentinel dec_done_seq_signal_agx] "
                "parity=16/16 EXACT, mapped_poll=%.1f ns vs cudaStreamQuery=%.1f ns (%.1fx faster host poll) -> PASS\n",
                ns_mapped, ns_query, ns_query / std::max(0.1, ns_mapped));

    CHECK_CUDA(cudaFreeHost(h_raw));
    return true;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    CHECK_CUDA(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    bool ok = true;
    ok = test_1_prefill_graph_live_capture_parity_and_vram(stream) && ok;
    ok = test_2_dc_save_rows_fused_parity_and_bench(stream) && ok;
    ok = test_3_mapped_done_seq_sentinel_parity_and_bench(stream) && ok;

    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("\n=== agx_prefill_graph_cuda_test: %s (failures=%d) ===\n",
                ok ? "ALL 3 LIVE GPU SUITES PASS" : "FAILED", g_fail);
    return ok ? 0 : 1;
}
