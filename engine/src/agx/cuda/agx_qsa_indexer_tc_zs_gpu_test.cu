// src/agx/cuda/agx_qsa_indexer_tc_zs_gpu_test.cu - Standalone Real-Silicon Parity, 262K 10-Needle Recall,
// CUDA-Graph Capture, compute-sanitizer & Cold-L2 Microbenchmark for Zero-Shadow Negative-VRAM In-Place
// QSA TC Indexer (Zero-Shadow: Mode 1 INT8 K_GRP=32 144 B/blk [-71.9% pooled VRAM]; Mode 2 FP16 256 B/blk [-50.0%]).

#include "strata/agx/env.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::kernels;

constexpr int kD = kQsaTcIdxDim;         // 128
constexpr int kH = kQsaTcIdxHeads;       // 4
constexpr int kR = kQsaTcIdxBlock;       // 4
constexpr int kCap = kQsaTcMaxWidth;     // 2051
constexpr size_t kCanaryElems = 64;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

template <typename T>
struct GuardedBuf {
    T* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n) {
        free_buf();
        count = n;
        CK(cudaMalloc(&raw, (n + 2 * kCanaryElems) * sizeof(T)));
        ptr = raw + kCanaryElems;
        std::vector<uint8_t> pat(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
        CK(cudaMemcpy(raw, pat.data(), pat.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ptr + count, pat.data(), pat.size(), cudaMemcpyHostToDevice));
    }

    bool check_canaries(const char* tag) const {
        std::vector<uint8_t> exp(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < exp.size(); ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
        std::vector<uint8_t> lo(exp.size()), hi(exp.size());
        CK(cudaMemcpy(lo.data(), raw, lo.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), ptr + count, hi.size(), cudaMemcpyDeviceToHost));
        if (lo != exp || hi != exp) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo=%d hi=%d\n", tag, int(lo == exp), int(hi == exp));
            return false;
        }
        return true;
    }

    void upload(const std::vector<T>& h) { CK(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice)); }
    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() { CK(cudaMemset(ptr, 0, count * sizeof(T))); }
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf() { free_buf(); }
};

QsaShapes make_shapes() {
    QsaShapes s{};
    s.idx_dim    = kD;
    s.idx_n_head = kH;
    s.idx_block  = kR;
    s.n_rot      = 64;
    s.idx_top_k  = kQsaTcTopKCells;
    return s;
}

void fill_step(int32_t* st, int64_t n_kv) {
    st[0] = static_cast<int32_t>(n_kv - 1);
    st[kStepNKv]   = static_cast<int32_t>(n_kv);
    st[kStepNBid]  = static_cast<int32_t>(n_kv / kR);
    st[kStepWidth] = static_cast<int32_t>(std::min<int64_t>(n_kv, kCap));
}

void rms_norm_vec(float* v, int dim, const float* gamma, float eps = 1e-6f) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) ss += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    const float sc = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (int i = 0; i < dim; ++i) v[i] = v[i] * sc * gamma[i];
}

double recall_at_k(const int32_t* ref, const int32_t* got, int64_t n) {
    std::unordered_set<int32_t> s(ref, ref + n);
    int64_t hits = 0;
    for (int64_t i = 0; i < n; ++i) if (s.count(got[i])) ++hits;
    return 100.0 * static_cast<double>(hits) / static_cast<double>(n);
}

bool has_block(const int32_t* ids, int64_t n, int32_t blk) {
    for (int c = 0; c < kR; ++c) {
        if (!std::binary_search(ids, ids + n, blk * kR + c)) return false;
    }
    return true;
}

__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_u4, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u4) {
        const uint32_t v = static_cast<uint32_t>(idx) ^ seed;
        buf[idx] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

// =================================================================================================
// Suite 1: In-Place Append (batch + steps + checkpoint dead-row) Bitwise Parity & Negative VRAM
// =================================================================================================

bool test_suite1_inplace_append_parity() {
    std::printf("\n[Suite 1] In-Place Append Parity (append_batch + append_steps + write_dead_row) & VRAM Math\n");
    const QsaShapes s = make_shapes();
    RopeScaling scaling{};
    scaling.freq_base = 1000000.0f;

    constexpr int64_t kMaxCells = 1024;
    constexpr int64_t kRows = kMaxCells / kR + 1;  // 257
    constexpr int64_t kBatchN = 103;               // 25 completed blocks + 3 tail tokens
    constexpr int kStepsN = 11;                    // crosses 3 more block boundaries -> total 114 cells (28 blocks + 2 tail)

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    std::mt19937 rng(12001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_raw(static_cast<size_t>(kBatchN + kStepsN) * kD);
    std::vector<float> h_gamma(kD);
    for (auto& v : h_raw) v = nd(rng);
    for (int d = 0; d < kD; ++d) h_gamma[d] = 0.85f + 0.004f * d;

    GuardedBuf<float> d_raw, d_gamma;
    d_raw.alloc(h_raw.size()); d_raw.upload(h_raw);
    d_gamma.alloc(kD);         d_gamma.upload(h_gamma);

    std::vector<int32_t> h_pos(kStepsN);
    for (int i = 0; i < kStepsN; ++i) h_pos[i] = static_cast<int32_t>(kBatchN + i);
    GuardedBuf<int32_t> d_pos;
    d_pos.alloc(kStepsN); d_pos.upload(h_pos);

    // Upstream FP32 reference indexer
    GuardedBuf<float> d_tail_ref, d_dead_ref, d_pool_ref;
    GuardedBuf<int32_t> d_bpos_ref;
    d_tail_ref.alloc((kR - 1) * kD); d_tail_ref.zero();
    d_dead_ref.alloc(kD);            d_dead_ref.zero();
    d_pool_ref.alloc(kRows * kD);    d_pool_ref.zero();
    d_bpos_ref.alloc(1);             d_bpos_ref.zero();
    QsaIndexerBuffers bref{d_tail_ref.ptr, d_dead_ref.ptr, d_pool_ref.ptr, d_bpos_ref.ptr, nullptr, 0};

    native_qsa_indexer_append_batch(d_raw.ptr, kBatchN, 0, 0, d_gamma.ptr, 1e-6f, bref, s, kMaxCells, scaling, stream);
    native_qsa_indexer_append_steps(d_raw.ptr + kBatchN * kD, d_pos.ptr, 1, kStepsN, 0,
                                    d_gamma.ptr, 1e-6f, bref, s, kMaxCells, scaling, stream);
    CK(cudaStreamSynchronize(stream));

    bool all_ok = true;
    for (int mode : {int(kQsaZsInt8KGrp32), int(kQsaZsFp16)}) {
        const size_t row_b = (mode == kQsaZsFp16) ? kQsaZsFp16RowBytes : kQsaZsInt8RowBytes;
        GuardedBuf<float> d_tail_zs, d_dead_zs;
        GuardedBuf<uint8_t> d_pool_zs, d_pool_expect;
        GuardedBuf<int32_t> d_bpos_zs;
        d_tail_zs.alloc((kR - 1) * kD); d_tail_zs.zero();
        d_dead_zs.alloc(kD);            d_dead_zs.zero();
        d_pool_zs.alloc(kRows * row_b); d_pool_zs.zero();
        d_pool_expect.alloc(kRows * row_b); d_pool_expect.zero();
        d_bpos_zs.alloc(1);             d_bpos_zs.zero();

        auto* zs_pooled_f = reinterpret_cast<float*>(d_pool_zs.ptr);
        cuda::qsa_zs_register_inplace(zs_pooled_f, kRows, -1, mode);

        QsaIndexerBuffers bzs{d_tail_zs.ptr, d_dead_zs.ptr, zs_pooled_f, d_bpos_zs.ptr, nullptr, 0};
        // Goes directly through native_qsa_indexer.cu thin AGX hooks!
        native_qsa_indexer_append_batch(d_raw.ptr, kBatchN, 0, 0, d_gamma.ptr, 1e-6f, bzs, s, kMaxCells, scaling, stream);
        native_qsa_indexer_append_steps(d_raw.ptr + kBatchN * kD, d_pos.ptr, 1, kStepsN, 0,
                                        d_gamma.ptr, 1e-6f, bzs, s, kMaxCells, scaling, stream);
        // Quantize upstream FP32 pooled rows into d_pool_expect for exact comparison!
        if (!cuda::qsa_zs_quantize_fp32_to_inplace(d_pool_ref.ptr, d_pool_expect.ptr, (kBatchN + kStepsN) / kR + 1, mode, stream)) {
            std::fprintf(stderr, "FAIL: quantize_fp32_to_inplace failed\n");
            return false;
        }
        CK(cudaStreamSynchronize(stream));

        const int64_t check_rows = (kBatchN + kStepsN) / kR + 1;  // 29 rows (28 completed + 1 spare dead row)
        std::vector<uint8_t> got, exp;
        d_pool_zs.download(got);
        d_pool_expect.download(exp);
        size_t byte_diffs = 0;
        for (size_t i = 0; i < static_cast<size_t>(check_rows) * row_b; ++i) {
            if (got[i] != exp[i]) ++byte_diffs;
        }

        // Also test checkpoint dead-row write helper (host & device paths)
        std::vector<float> h_dead_ref;
        d_dead_ref.download(h_dead_ref);
        const bool dr_ok = cuda::qsa_zs_write_inplace_dead_row(zs_pooled_f, check_rows, h_dead_ref.data(), true, stream, true);
        std::vector<uint8_t> got2;
        d_pool_zs.download(got2);
        size_t dead_diffs = 0;
        for (size_t i = 0; i < row_b; ++i) {
            if (got2[static_cast<size_t>(check_rows) * row_b + i] != exp[static_cast<size_t>(check_rows - 1) * row_b + i]) {
                ++dead_diffs;
            }
        }

        const bool can_ok = d_pool_zs.check_canaries("s1_pool_zs") && d_tail_zs.check_canaries("s1_tail_zs");
        cuda::qsa_zs_unregister_inplace(zs_pooled_f);

        const double vram_saved_pct = 100.0 * (1.0 - static_cast<double>(row_b) / 512.0);
        const bool ok = dr_ok && can_ok && (byte_diffs == 0) && (dead_diffs == 0);
        std::printf("  Mode %d (%zu B/blk, -%.1f%% pooled VRAM, 0 B shadow): append_byte_diffs=%zu | dead_row_diffs=%zu -> %s\n",
                    mode, row_b, vram_saved_pct, byte_diffs, dead_diffs, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    CK(cudaStreamDestroy(stream));
    return all_ok;
}

// =================================================================================================
// Suite 2 & 3: Short-Context Exact Identity + 262K 10-Needle Haystack + Tie-Break + Graph Capture
// =================================================================================================

bool test_suite2_and_3_262k_needles_and_graph() {
    std::printf("\n[Suite 2 & 3] Short-Context Identity (KL=0.0) + 262K (65,536 blks) 10-Needle Recall + Graph Capture\n");
    const QsaShapes s = make_shapes();
    constexpr int64_t kNBid = 65536;
    constexpr int64_t kMaxBlocks = kNBid + 1;
    constexpr int64_t kNKv262K = kNBid * kR + 2;  // 262,146 cells (w_tail = 2)
    constexpr int kNumNeedles = 10;

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    std::mt19937 rng(262144u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> gamma(kD);
    for (int d = 0; d < kD; ++d) {
        gamma[d] = 0.85f + 0.50f * std::sin(d * 0.21f) + ((d == 17 || d == 73) ? 1.3f : 0.0f);
    }

    std::vector<float> h_pooled(static_cast<size_t>(kMaxBlocks) * kD);
    for (int64_t b = 0; b < kMaxBlocks; ++b) {
        float* row = h_pooled.data() + static_cast<size_t>(b) * kD;
        for (int d = 0; d < kD; ++d) row[d] = nd(rng);
        rms_norm_vec(row, kD, gamma.data());
    }
    std::vector<float> h_dead(h_pooled.begin(), h_pooled.begin() + kD);

    // 10 planted needles spanning the ENTIRE 262K context (incl. block 0, odd edge 17, 65534, 65535!)
    const int32_t needle_blks[kNumNeedles] = {0, 17, 4096, 16384, 24576, 32768, 45056, 57344, 65534, 65535};
    std::vector<float> h_q(static_cast<size_t>(kNumNeedles) * kH * kD);
    for (int ni = 0; ni < kNumNeedles; ++ni) {
        const float* nkey = h_pooled.data() + static_cast<size_t>(needle_blks[ni]) * kD;
        for (int h = 0; h < kH; ++h) {
            float* qh = h_q.data() + (static_cast<size_t>(ni) * kH + h) * kD;
            const float align = (h == 0 || h == 2) ? 0.85f : 0.15f;
            for (int d = 0; d < kD; ++d) qh[d] = align * nkey[d] + (1.0f - align) * nd(rng);
            rms_norm_vec(qh, kD, gamma.data());
        }
    }

    GuardedBuf<float> d_pooled_fp32, d_dead, d_q, d_scores_ref, d_scores_zs;
    GuardedBuf<uint8_t> d_pooled_m1, d_pooled_m2;
    GuardedBuf<int32_t> d_steps, d_ids_ref, d_ids_zs;
    d_pooled_fp32.alloc(h_pooled.size()); d_pooled_fp32.upload(h_pooled);
    d_dead.alloc(kD);                     d_dead.upload(h_dead);
    d_q.alloc(h_q.size());                d_q.upload(h_q);
    d_pooled_m1.alloc(static_cast<size_t>(kMaxBlocks) * kQsaZsInt8RowBytes);
    d_pooled_m2.alloc(static_cast<size_t>(kMaxBlocks) * kQsaZsFp16RowBytes);
    d_scores_ref.alloc(static_cast<size_t>(kNumNeedles) * kMaxBlocks);
    d_scores_zs.alloc(static_cast<size_t>(kNumNeedles) * kMaxBlocks);
    d_steps.alloc(static_cast<size_t>(kNumNeedles) * kStepCount);
    d_ids_ref.alloc(static_cast<size_t>(kNumNeedles) * kCap); d_ids_ref.zero();
    d_ids_zs.alloc(static_cast<size_t>(kNumNeedles) * kCap);  d_ids_zs.zero();

    // Pack FP32 keys -> In-Place Mode 1 (INT8 144B) & Mode 2 (FP16 256B)
    if (!cuda::qsa_zs_quantize_fp32_to_inplace(d_pooled_fp32.ptr, d_pooled_m1.ptr, kMaxBlocks, kQsaZsInt8KGrp32, stream) ||
        !cuda::qsa_zs_quantize_fp32_to_inplace(d_pooled_fp32.ptr, d_pooled_m2.ptr, kMaxBlocks, kQsaZsFp16, stream)) {
        std::fprintf(stderr, "FAIL: quantize_fp32_to_inplace failed\n");
        return false;
    }
    CK(cudaStreamSynchronize(stream));

    bool all_ok = true;

    // ---- Suite 2: Short-context identity (n_kv <= 2051 -> 0 mismatches -> KL = 0.0!) ----
    for (int64_t skv : {int64_t(1), int64_t(4), int64_t(17), int64_t(512), int64_t(2048), int64_t(2051)}) {
        std::vector<int32_t> h_st(kNumNeedles * kStepCount, 0);
        for (int q = 0; q < kNumNeedles; ++q) fill_step(h_st.data() + q * kStepCount, skv);
        d_steps.upload(h_st);
        qsa_block_scores(d_pooled_fp32.ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, kNumNeedles, kMaxBlocks, s, d_scores_ref.ptr, stream);
        qsa_block_topk(d_scores_ref.ptr, d_steps.ptr, kNumNeedles, kMaxBlocks, kCap, s, d_ids_ref.ptr, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<int32_t> ref_ids; d_ids_ref.download(ref_ids);

        for (int mode : {int(kQsaZsInt8KGrp32), int(kQsaZsFp16)}) {
            const void* p_in = (mode == kQsaZsFp16) ? static_cast<const void*>(d_pooled_m2.ptr) : static_cast<const void*>(d_pooled_m1.ptr);
            d_ids_zs.zero();
            if (!cuda::qsa_zs_select_direct(p_in, mode, d_dead.ptr, d_q.ptr, d_steps.ptr,
                                            kNumNeedles, kMaxBlocks, kCap, d_ids_zs.ptr, stream)) return false;
            CK(cudaStreamSynchronize(stream));
            std::vector<int32_t> got_ids; d_ids_zs.download(got_ids);
            for (int q = 0; q < kNumNeedles; ++q) {
                for (int64_t i = 0; i < skv; ++i) {
                    if (ref_ids[q * kCap + i] != got_ids[q * kCap + i]) {
                        std::fprintf(stderr, "FAIL Suite 2: short ctx skv=%lld mode=%d mismatch!\n", (long long) skv, mode);
                        return false;
                    }
                }
            }
        }
    }
    std::printf("  Short-context Suite A (n_kv=1..2051, Modes 1 & 2): 0 mismatches -> KL = 0.000000 [PASS]\n");

    // ---- Suite 3A: 262K 10-Needle Haystack + Fallback Scores-Only SQNR + CUDA Graph Capture ----
    std::vector<int32_t> h_st(kNumNeedles * kStepCount, 0);
    for (int q = 0; q < kNumNeedles; ++q) fill_step(h_st.data() + q * kStepCount, kNKv262K);
    d_steps.upload(h_st);

    qsa_block_scores(d_pooled_fp32.ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, kNumNeedles, kMaxBlocks, s, d_scores_ref.ptr, stream);
    qsa_block_topk(d_scores_ref.ptr, d_steps.ptr, kNumNeedles, kMaxBlocks, kCap, s, d_ids_ref.ptr, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<int32_t> ref_ids; d_ids_ref.download(ref_ids);
    std::vector<float> ref_sc;    d_scores_ref.download(ref_sc);

    for (int mode : {int(kQsaZsInt8KGrp32), int(kQsaZsFp16)}) {
        auto* p_in = reinterpret_cast<float*>((mode == kQsaZsFp16) ? d_pooled_m2.ptr : d_pooled_m1.ptr);
        cuda::qsa_zs_register_inplace(p_in, kMaxBlocks, -1, mode);

        // Pre-warm scratch outside capture, then capture a CUDA Graph and replay 4x (proves self-zeroing g_hist!)
        int dev = 0; CK(cudaGetDevice(&dev));
        if (!cuda::qsa_zs_prepare_scratch(dev, kNumNeedles, kMaxBlocks)) return false;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        const bool ok_sel = cuda::try_qsa_zs_select_single(p_in, d_dead.ptr, d_q.ptr, d_steps.ptr,
                                                           kNumNeedles, kMaxBlocks, kCap, s, d_ids_zs.ptr, stream);
        CK(cudaStreamEndCapture(stream, &graph));
        if (!ok_sel) { std::fprintf(stderr, "FAIL: graph capture try_qsa_zs_select_single mode=%d\n", mode); return false; }
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<int32_t> first_run;
        bool graph_det = true;
        for (int rep = 0; rep < 4; ++rep) {
            d_ids_zs.zero();
            CK(cudaGraphLaunch(exec, stream));
            CK(cudaStreamSynchronize(stream));
            std::vector<int32_t> cur; d_ids_zs.download(cur);
            if (rep == 0) first_run = cur;
            else if (cur != first_run) graph_det = false;
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        // Also test fallback scores-only hook through qsa_block_scores (qsa_select.cu thin hook!)
        d_scores_zs.zero();
        qsa_block_scores(p_in, d_dead.ptr, d_q.ptr, d_steps.ptr, kNumNeedles, kMaxBlocks, s, d_scores_zs.ptr, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<float> got_sc; d_scores_zs.download(got_sc);

        double sig2 = 0.0, err2 = 0.0;
        for (int q = 0; q < kNumNeedles; ++q) {
            for (int64_t b = 0; b < kNBid; ++b) {
                const double r = ref_sc[static_cast<size_t>(q) * kMaxBlocks + b];
                const double g = got_sc[static_cast<size_t>(q) * kMaxBlocks + b];
                sig2 += r * r;
                err2 += (g - r) * (g - r);
            }
        }
        const double sqnr_db = 10.0 * std::log10(sig2 / std::max(err2, 1e-30));

        int needle_hits = 0;
        bool asc_ok = true, tail_ok = true;
        double avg_rec = 0.0;
        for (int q = 0; q < kNumNeedles; ++q) {
            const int32_t* rid = ref_ids.data() + q * kCap;
            const int32_t* gid = first_run.data() + q * kCap;
            if (has_block(gid, kCap, needle_blks[q])) ++needle_hits;
            avg_rec += recall_at_k(rid, gid, kCap) / kNumNeedles;
            for (int i = 1; i < kCap; ++i) if (gid[i] <= gid[i - 1]) asc_ok = false;
            // Verify tail cells (262144, 262145) ALWAYS selected!
            if (gid[kCap - 2] != static_cast<int32_t>(kNBid * kR) ||
                gid[kCap - 1] != static_cast<int32_t>(kNBid * kR + 1)) tail_ok = false;
        }
        cuda::qsa_zs_unregister_inplace(p_in);

        const double min_sqnr = (mode == kQsaZsFp16) ? 58.0 : 38.0;
        const double min_rec  = (mode == kQsaZsFp16) ? 99.0 : 95.0;
        const bool ok = graph_det && asc_ok && tail_ok && (needle_hits == kNumNeedles) &&
                        (sqnr_db >= min_sqnr) && (avg_rec >= min_rec);
        std::printf("  262K Mode %d: needles=%d/%d | Top-2051 recall=%.2f%% | SQNR=%.2f dB | graph_4x_det=%d | tail=%d -> %s\n",
                    mode, needle_hits, kNumNeedles, avg_rec, sqnr_db, int(graph_det), int(tail_ok), ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    // ---- Suite 3B: Exact Tie-Breaking on Constant Keys ----
    {
        constexpr int64_t kTieBlocks = 4096;
        std::vector<float> flat_k(static_cast<size_t>(kTieBlocks + 1) * kD, 0.25f);
        std::vector<float> flat_q(kH * kD, 0.5f);
        GuardedBuf<float> dk, dq, dsc;
        GuardedBuf<uint8_t> dkm1, dkm2;
        GuardedBuf<int32_t> dst, did_r, did_z;
        dk.alloc(flat_k.size()); dk.upload(flat_k);
        dq.alloc(flat_q.size()); dq.upload(flat_q);
        dsc.alloc(kTieBlocks + 1);
        dkm1.alloc(static_cast<size_t>(kTieBlocks + 1) * kQsaZsInt8RowBytes);
        dkm2.alloc(static_cast<size_t>(kTieBlocks + 1) * kQsaZsFp16RowBytes);
        dst.alloc(kStepCount); did_r.alloc(kCap); did_z.alloc(kCap);
        std::vector<int32_t> st1(kStepCount, 0); fill_step(st1.data(), kTieBlocks * kR + 3);
        dst.upload(st1);

        qsa_block_scores(dk.ptr, dk.ptr, dq.ptr, dst.ptr, 1, kTieBlocks + 1, s, dsc.ptr, stream);
        qsa_block_topk(dsc.ptr, dst.ptr, 1, kTieBlocks + 1, kCap, s, did_r.ptr, stream);
        (void) cuda::qsa_zs_quantize_fp32_to_inplace(dk.ptr, dkm1.ptr, kTieBlocks + 1, kQsaZsInt8KGrp32, stream);
        (void) cuda::qsa_zs_quantize_fp32_to_inplace(dk.ptr, dkm2.ptr, kTieBlocks + 1, kQsaZsFp16, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<int32_t> r1; did_r.download(r1);

        for (int mode : {int(kQsaZsInt8KGrp32), int(kQsaZsFp16)}) {
            const void* p = (mode == kQsaZsFp16) ? static_cast<const void*>(dkm2.ptr) : static_cast<const void*>(dkm1.ptr);
            if (!cuda::qsa_zs_select_direct(p, mode, dk.ptr, dq.ptr, dst.ptr, 1, kTieBlocks + 1, kCap, did_z.ptr, stream)) return false;
            CK(cudaStreamSynchronize(stream));
            std::vector<int32_t> g1; did_z.download(g1);
            if (g1 != r1) {
                std::fprintf(stderr, "FAIL Suite 3B: constant tie-breaking mismatch mode=%d!\n", mode);
                return false;
            }
        }
        std::printf("  Constant-score tie-breaking (w_tail=3, Modes 1 & 2): 0 mismatches [PASS]\n");
    }

    // ---- Suite 3C: >32 Distinct Slots (nq=48) Multi-Flush Scores-Only & Fused Select Regression ----
    {
        constexpr int kSlots48 = 48;  // Strictly > kQsaTcMaxPairs (32) -> forces multi-flush!
        constexpr int64_t kBlk48 = 600;
        constexpr int64_t kMaxBlk48 = kBlk48 + 1;
        constexpr int64_t kNKv48 = kBlk48 * kR + 2;  // 2,402 cells (> 2,051 -> active Top-K + tail=2)

        std::vector<float> h_fp32_48(static_cast<size_t>(kSlots48) * kMaxBlk48 * kD);
        std::vector<float> h_q48(static_cast<size_t>(kSlots48) * kH * kD);
        std::vector<int32_t> h_needle48(kSlots48);
        for (int sl = 0; sl < kSlots48; ++sl) {
            float* sbase = h_fp32_48.data() + static_cast<size_t>(sl) * kMaxBlk48 * kD;
            for (int64_t b = 0; b < kMaxBlk48; ++b) {
                float* row = sbase + static_cast<size_t>(b) * kD;
                for (int d = 0; d < kD; ++d) row[d] = nd(rng);
                rms_norm_vec(row, kD, gamma.data());
            }
            const int32_t nb = static_cast<int32_t>((sl * 11 + 7) % kBlk48);
            h_needle48[sl] = nb;
            const float* nkey = sbase + static_cast<size_t>(nb) * kD;
            for (int h = 0; h < kH; ++h) {
                float* qh = h_q48.data() + (static_cast<size_t>(sl) * kH + h) * kD;
                const float align = (h == 0 || h == 2) ? 0.88f : 0.12f;
                for (int d = 0; d < kD; ++d) qh[d] = align * nkey[d] + (1.0f - align) * nd(rng);
                rms_norm_vec(qh, kD, gamma.data());
            }
        }

        GuardedBuf<float> d_fp32_48, d_q48, d_sc_ref48, d_sc_zs48;
        GuardedBuf<uint8_t> d_m1_48, d_m2_48;
        GuardedBuf<int32_t> d_st48, d_id48;
        const size_t fp32_stride = static_cast<size_t>(kMaxBlk48) * kD;
        const size_t m1_stride   = static_cast<size_t>(kMaxBlk48) * kQsaZsInt8RowBytes;
        const size_t m2_stride   = static_cast<size_t>(kMaxBlk48) * kQsaZsFp16RowBytes;
        d_fp32_48.alloc(h_fp32_48.size()); d_fp32_48.upload(h_fp32_48);
        d_q48.alloc(h_q48.size());         d_q48.upload(h_q48);
        d_sc_ref48.alloc(static_cast<size_t>(kSlots48) * kMaxBlk48); d_sc_ref48.zero();
        d_sc_zs48.alloc(static_cast<size_t>(kSlots48) * kMaxBlk48);  d_sc_zs48.zero();
        d_m1_48.alloc(static_cast<size_t>(kSlots48) * m1_stride);
        d_m2_48.alloc(static_cast<size_t>(kSlots48) * m2_stride);
        d_st48.alloc(static_cast<size_t>(kSlots48) * kStepCount);
        d_id48.alloc(static_cast<size_t>(kSlots48) * kCap);          d_id48.zero();

        std::vector<int32_t> h_st48(static_cast<size_t>(kSlots48) * kStepCount, 0);
        for (int sl = 0; sl < kSlots48; ++sl) fill_step(h_st48.data() + sl * kStepCount, kNKv48);
        d_st48.upload(h_st48);

        if (!cuda::qsa_zs_quantize_fp32_to_inplace(d_fp32_48.ptr, d_m1_48.ptr,
                                                   static_cast<int64_t>(kSlots48) * kMaxBlk48, kQsaZsInt8KGrp32, stream) ||
            !cuda::qsa_zs_quantize_fp32_to_inplace(d_fp32_48.ptr, d_m2_48.ptr,
                                                   static_cast<int64_t>(kSlots48) * kMaxBlk48, kQsaZsFp16, stream)) {
            std::fprintf(stderr, "FAIL Suite 3C: quantize_fp32_to_inplace failed\n");
            return false;
        }
        // Compute per-slot exact FP32 reference scores
        for (int sl = 0; sl < kSlots48; ++sl) {
            const float* sp = d_fp32_48.ptr + static_cast<size_t>(sl) * fp32_stride;
            qsa_block_scores(sp, sp, d_q48.ptr + static_cast<size_t>(sl) * kH * kD,
                             d_st48.ptr + static_cast<size_t>(sl) * kStepCount,
                             1, kMaxBlk48, s, d_sc_ref48.ptr + static_cast<size_t>(sl) * kMaxBlk48, stream);
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<float> ref_sc48; d_sc_ref48.download(ref_sc48);

        int dev = 0; CK(cudaGetDevice(&dev));
        if (!cuda::qsa_zs_prepare_scratch(dev, kQsaTcMaxQueries, kMaxBlk48)) return false;

        for (int mode : {int(kQsaZsInt8KGrp32), int(kQsaZsFp16)}) {
            const size_t stride = (mode == kQsaZsFp16) ? m2_stride : m1_stride;
            uint8_t* base = (mode == kQsaZsFp16) ? d_m2_48.ptr : d_m1_48.ptr;
            std::vector<const float*> p_ptrs(kSlots48), d_ptrs(kSlots48);
            for (int sl = 0; sl < kSlots48; ++sl) {
                p_ptrs[sl] = reinterpret_cast<const float*>(base + static_cast<size_t>(sl) * stride);
                d_ptrs[sl] = d_fp32_48.ptr + static_cast<size_t>(sl) * fp32_stride;
                cuda::qsa_zs_register_inplace(p_ptrs[sl], kMaxBlk48, -1, mode);
            }

            d_sc_zs48.zero();
            const bool sc_ok = cuda::try_qsa_zs_block_scores_slots(
                p_ptrs.data(), d_ptrs.data(), d_q48.ptr, d_st48.ptr,
                kSlots48, kMaxBlk48, s, d_sc_zs48.ptr, stream);

            // Also verify CUDA-Graph-captured multi-flush try_qsa_zs_select_slots on 48 distinct slots!
            cudaGraph_t g48 = nullptr;
            cudaGraphExec_t e48 = nullptr;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            const bool sel_ok = cuda::try_qsa_zs_select_slots(
                p_ptrs.data(), d_ptrs.data(), d_q48.ptr, d_st48.ptr,
                kSlots48, kMaxBlk48, kCap, s, d_id48.ptr, stream);
            CK(cudaStreamEndCapture(stream, &g48));
            if (sel_ok) {
                CK(cudaGraphInstantiate(&e48, g48, nullptr, nullptr, 0));
                d_id48.zero();
                CK(cudaGraphLaunch(e48, stream));
                CK(cudaStreamSynchronize(stream));
                CK(cudaGraphExecDestroy(e48));
            }
            CK(cudaGraphDestroy(g48));

            for (int sl = 0; sl < kSlots48; ++sl) cuda::qsa_zs_unregister_inplace(p_ptrs[sl]);

            std::vector<float> got_sc48; d_sc_zs48.download(got_sc48);
            std::vector<int32_t> got_id48; d_id48.download(got_id48);

            double sig2 = 0.0, err2 = 0.0;
            for (int sl = 0; sl < kSlots48; ++sl) {
                for (int64_t b = 0; b < kBlk48; ++b) {
                    const double r = ref_sc48[static_cast<size_t>(sl) * kMaxBlk48 + b];
                    const double g = got_sc48[static_cast<size_t>(sl) * kMaxBlk48 + b];
                    sig2 += r * r;
                    err2 += (g - r) * (g - r);
                }
            }
            const double sqnr_db = 10.0 * std::log10(sig2 / std::max(err2, 1e-30));

            int hits48 = 0;
            bool asc48 = true, tail48 = true;
            for (int sl = 0; sl < kSlots48; ++sl) {
                const int32_t* gid = got_id48.data() + static_cast<size_t>(sl) * kCap;
                if (has_block(gid, kCap, h_needle48[sl])) ++hits48;
                for (int i = 1; i < kCap; ++i) if (gid[i] <= gid[i - 1]) asc48 = false;
                if (gid[kCap - 2] != static_cast<int32_t>(kBlk48 * kR) ||
                    gid[kCap - 1] != static_cast<int32_t>(kBlk48 * kR + 1)) tail48 = false;
            }
            const double min_sqnr = (mode == kQsaZsFp16) ? 58.0 : 38.0;
            const bool can48 = d_sc_zs48.check_canaries("s3c_sc") && d_id48.check_canaries("s3c_id") &&
                               d_m1_48.check_canaries("s3c_m1") && d_m2_48.check_canaries("s3c_m2");
            const bool ok48 = sc_ok && sel_ok && can48 && asc48 && tail48 && (hits48 == kSlots48) && (sqnr_db >= min_sqnr);
            std::printf("  >32-pair multi-flush (48 distinct slots) Mode %d: sc=%d sel=%d needles=%d/%d SQNR=%.2f dB asc=%d tail=%d -> %s\n",
                        mode, int(sc_ok), int(sel_ok), hits48, kSlots48, sqnr_db, int(asc48), int(tail48), ok48 ? "PASS" : "FAIL");
            all_ok = all_ok && ok48;
        }
    }

    const bool can_ok = d_ids_zs.check_canaries("s3_ids_zs") &&
                        d_pooled_m1.check_canaries("s3_m1") &&
                        d_pooled_m2.check_canaries("s3_m2");
    CK(cudaStreamDestroy(stream));
    return all_ok && can_ok;
}

// =================================================================================================
// Suite 4: Cold-L2 Microbenchmark on Solo GPU (128K & 262K, Single-Slot & Multi-Slot c=1..24)
// =================================================================================================

bool run_suite4_cold_l2_microbench() {
    std::printf("\n[Suite 4] Cold-L2 Microbenchmark (96 MiB L2 flush, 912 GB/s P2 / 1,008 GB/s Spec)\n");
    const QsaShapes s = make_shapes();
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    constexpr size_t kFlushBytes = 96ull * 1024 * 1024;
    uint4* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));
    const size_t n_flush_u4 = kFlushBytes / sizeof(uint4);
    auto flush_l2 = [&](uint32_t seed) {
        l2_flush_kernel<<<static_cast<unsigned>((n_flush_u4 + 255) / 256), 256, 0, stream>>>(d_flush, n_flush_u4, seed);
    };

    constexpr int64_t kMaxBlocks = 65537;  // 262K
    constexpr int kMaxSlots = 16;          // 16 distinct slots x 32 MiB FP32 = 512 MiB (fits easily on solo GPU!)
    constexpr int kMaxNq = 24;

    float *d_fp32_slots = nullptr, *d_dead = nullptr, *d_q = nullptr, *d_scores = nullptr;
    uint8_t *d_m1_slots = nullptr, *d_m2_slots = nullptr;
    int32_t *d_steps = nullptr, *d_ids = nullptr;

    const size_t fp32_slot_floats = static_cast<size_t>(kMaxBlocks) * kD;
    const size_t m1_slot_bytes    = static_cast<size_t>(kMaxBlocks) * kQsaZsInt8RowBytes;
    const size_t m2_slot_bytes    = static_cast<size_t>(kMaxBlocks) * kQsaZsFp16RowBytes;

    CK(cudaMalloc(&d_fp32_slots, kMaxSlots * fp32_slot_floats * sizeof(float)));
    CK(cudaMalloc(&d_m1_slots,   kMaxSlots * m1_slot_bytes));
    CK(cudaMalloc(&d_m2_slots,   kMaxSlots * m2_slot_bytes));
    CK(cudaMalloc(&d_dead,       kD * sizeof(float)));
    CK(cudaMalloc(&d_q,          static_cast<size_t>(kMaxNq) * kH * kD * sizeof(float)));
    CK(cudaMalloc(&d_scores,     static_cast<size_t>(kMaxNq) * kMaxBlocks * sizeof(float)));
    CK(cudaMalloc(&d_steps,      static_cast<size_t>(kMaxNq) * kStepCount * sizeof(int32_t)));
    CK(cudaMalloc(&d_ids,        static_cast<size_t>(kMaxNq) * kCap * sizeof(int32_t)));

    CK(cudaMemset(d_fp32_slots, 0, kMaxSlots * fp32_slot_floats * sizeof(float)));
    CK(cudaMemset(d_m1_slots,   0, kMaxSlots * m1_slot_bytes));
    CK(cudaMemset(d_m2_slots,   0, kMaxSlots * m2_slot_bytes));
    CK(cudaMemset(d_dead,       0, kD * sizeof(float)));
    CK(cudaMemset(d_q,          0, static_cast<size_t>(kMaxNq) * kH * kD * sizeof(float)));

    for (int sl = 0; sl < kMaxSlots; ++sl) {
        cuda::qsa_zs_register_inplace(reinterpret_cast<const float*>(d_m1_slots + sl * m1_slot_bytes), kMaxBlocks, -1, kQsaZsInt8KGrp32);
        cuda::qsa_zs_register_inplace(reinterpret_cast<const float*>(d_m2_slots + sl * m2_slot_bytes), kMaxBlocks, -1, kQsaZsFp16);
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    auto bench_us = [&](auto fn, int warmup, int iters) -> double {
        for (int i = 0; i < warmup; ++i) { flush_l2(static_cast<uint32_t>(i)); fn(); }
        CK(cudaStreamSynchronize(stream));
        double tot_ms = 0.0;
        for (int i = 0; i < iters; ++i) {
            flush_l2(static_cast<uint32_t>(200 + i));
            CK(cudaEventRecord(ev0, stream));
            fn();
            CK(cudaEventRecord(ev1, stream));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            tot_ms += ms;
        }
        return (tot_ms * 1000.0) / iters;
    };

    struct Case { const char* name; int64_t n_bid; int slots; int ntok_per_slot; };
    const Case cases[] = {
        {"128K c=1  T=1 (single)",  32768, 1,  1},
        {"128K c=1  T=5 (spec)",    32768, 1,  5},
        {"128K c=12 T=2 (24 rows)", 32768, 12, 2},
        {"262K c=1  T=1 (single)",  65536, 1,  1},
        {"262K c=1  T=5 (spec)",    65536, 1,  5},
        {"262K c=12 T=2 (24 rows)", 65536, 12, 2},
        {"262K c=16 T=1 (16 rows)", 65536, 16, 1},
    };

    double min_262k_speedup = 1e9;
    std::printf("  %-24s | Upstream us | ZS-M1(I8) us (spd, %%P2) | ZS-M2(F16) us (spd, %%P2)\n", "Case");
    std::printf("  -------------------------+-------------+-------------------------+-------------------------\n");

    for (const auto& c : cases) {
        if (c.slots > kScoreMaxGroups) continue;
        const int nq = c.slots * c.ntok_per_slot;
        const int64_t mb = c.n_bid + 1;
        std::vector<int32_t> h_st(static_cast<size_t>(nq) * kStepCount, 0);
        for (int q = 0; q < nq; ++q) fill_step(h_st.data() + q * kStepCount, c.n_bid * kR + 2);
        CK(cudaMemcpy(d_steps, h_st.data(), h_st.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        QsaScoreGroups g_up{}, g_m1{}, g_m2{};
        g_up.ng = g_m1.ng = g_m2.ng = c.slots;
        for (int sl = 0; sl < c.slots; ++sl) {
            g_up.pooled[sl] = d_fp32_slots + static_cast<size_t>(sl) * fp32_slot_floats;
            g_m1.pooled[sl] = reinterpret_cast<const float*>(d_m1_slots + static_cast<size_t>(sl) * m1_slot_bytes);
            g_m2.pooled[sl] = reinterpret_cast<const float*>(d_m2_slots + static_cast<size_t>(sl) * m2_slot_bytes);
            g_up.dead[sl]   = g_m1.dead[sl] = g_m2.dead[sl] = d_dead;
            g_up.first[sl]  = g_m1.first[sl] = g_m2.first[sl] = sl * c.ntok_per_slot;
            g_up.ntok[sl]   = g_m1.ntok[sl]  = g_m2.ntok[sl]  = c.ntok_per_slot;
        }

        const double up_us = bench_us([&]() {
            if (c.slots == 1) {
                qsa_block_scores(g_up.pooled[0], d_dead, d_q, d_steps, nq, mb, s, d_scores, stream);
            } else {
                qsa_block_scores_slot_groups(g_up, d_q, d_steps, mb, s, d_scores, stream);
            }
            qsa_block_topk(d_scores, d_steps, nq, mb, kCap, s, d_ids, stream);
        }, 2, 12);

        const double m1_us = bench_us([&]() {
            if (c.slots == 1) {
                (void) cuda::try_qsa_zs_select_single(g_m1.pooled[0], d_dead, d_q, d_steps, nq, mb, kCap, s, d_ids, stream);
            } else {
                (void) cuda::try_qsa_zs_select_groups(g_m1, d_q, d_steps, mb, kCap, s, d_ids, stream);
            }
        }, 2, 12);

        const double m2_us = bench_us([&]() {
            if (c.slots == 1) {
                (void) cuda::try_qsa_zs_select_single(g_m2.pooled[0], d_dead, d_q, d_steps, nq, mb, kCap, s, d_ids, stream);
            } else {
                (void) cuda::try_qsa_zs_select_groups(g_m2, d_q, d_steps, mb, kCap, s, d_ids, stream);
            }
        }, 2, 12);

        const double m1_gb = (static_cast<double>(c.slots) * c.n_bid * kQsaZsInt8RowBytes) / (m1_us * 1e3);
        const double m2_gb = (static_cast<double>(c.slots) * c.n_bid * kQsaZsFp16RowBytes) / (m2_us * 1e3);
        const double spd1 = up_us / m1_us;
        const double spd2 = up_us / m2_us;
        if (c.n_bid == 65536) min_262k_speedup = std::min(min_262k_speedup, spd1);

        std::printf("  %-24s | %8.1f us | %7.1f us (%4.2fx, %4.1f%%) | %7.1f us (%4.2fx, %4.1f%%)\n",
                    c.name, up_us,
                    m1_us, spd1, 100.0 * m1_gb / 912.0,
                    m2_us, spd2, 100.0 * m2_gb / 912.0);
    }

    for (int sl = 0; sl < kMaxSlots; ++sl) {
        cuda::qsa_zs_unregister_inplace(reinterpret_cast<const float*>(d_m1_slots + sl * m1_slot_bytes));
        cuda::qsa_zs_unregister_inplace(reinterpret_cast<const float*>(d_m2_slots + sl * m2_slot_bytes));
    }
    int dev = 0; CK(cudaGetDevice(&dev));
    cuda::qsa_zs_release_device(dev);

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_fp32_slots)); CK(cudaFree(d_m1_slots)); CK(cudaFree(d_m2_slots));
    CK(cudaFree(d_dead)); CK(cudaFree(d_q)); CK(cudaFree(d_scores));
    CK(cudaFree(d_steps)); CK(cudaFree(d_ids)); CK(cudaFree(d_flush));
    CK(cudaStreamDestroy(stream));

    const bool ok = (min_262k_speedup >= 1.50);
    std::printf("  -> Suite 4 262K Speedup Gate (Mode 1 >= 1.50x): min=%.2fx -> %s\n",
                min_262k_speedup, ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 5: STRATA_QSA_ZS_PF_TILED=1 (QM=32 Tiled Zero-Shadow Prefill Scorer, 16x Key Reuse)
//          Exact Parity (max_abs <= 1e-5 + bit-identical qsa_block_topk) & Cold-L2 Speedup
// =================================================================================================

static void set_pf_tiled_env(bool on) {
#if defined(_WIN32)
    _putenv_s("STRATA_QSA_ZS_PF_TILED", on ? "1" : "0");
#else
    setenv("STRATA_QSA_ZS_PF_TILED", on ? "1" : "0", 1);
#endif
    strata::agx::reset_env_for_tests();
}

bool test_suite5_pf_tiled_parity_and_bench(bool run_bench, bool fast_san) {
    std::printf("\n[Suite 5] STRATA_QSA_ZS_PF_TILED=1 QM=32 Tiled Zero-Shadow Prefill Scorer (INT8 & FP16)\n");
    const QsaShapes s = make_shapes();
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    const int64_t kMaxReach  = fast_san ? 1024 : 48500;
    const int64_t kMaxBlocks = kMaxReach + 1;
    const int kMaxNq         = fast_san ? 63 : 256;

    std::mt19937 rng(61005u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> gamma(kD);
    for (int d = 0; d < kD; ++d) gamma[d] = 0.85f + 0.35f * std::sin(d * 0.19f);

    std::vector<float> h_pooled(static_cast<size_t>(kMaxBlocks) * kD);
    for (int64_t b = 0; b < kMaxBlocks; ++b) {
        float* row = h_pooled.data() + static_cast<size_t>(b) * kD;
        for (int d = 0; d < kD; ++d) row[d] = nd(rng);
        rms_norm_vec(row, kD, gamma.data());
    }
    std::vector<float> h_dead(h_pooled.begin(), h_pooled.begin() + kD);

    std::vector<float> h_q(static_cast<size_t>(kMaxNq) * kH * kD);
    for (int q = 0; q < kMaxNq; ++q) {
        for (int h = 0; h < kH; ++h) {
            float* qh = h_q.data() + (static_cast<size_t>(q) * kH + h) * kD;
            for (int d = 0; d < kD; ++d) qh[d] = nd(rng);
            rms_norm_vec(qh, kD, gamma.data());
        }
    }

    GuardedBuf<float> d_pooled_fp32, d_dead, d_q, d_scores_ref, d_scores_tiled;
    GuardedBuf<uint8_t> d_pooled_m1, d_pooled_m2;
    GuardedBuf<int32_t> d_steps, d_ids_ref, d_ids_tiled;

    d_pooled_fp32.alloc(h_pooled.size()); d_pooled_fp32.upload(h_pooled);
    d_dead.alloc(kD);                     d_dead.upload(h_dead);
    d_q.alloc(h_q.size());                d_q.upload(h_q);
    d_pooled_m1.alloc(static_cast<size_t>(kMaxBlocks) * kQsaZsInt8RowBytes);
    d_pooled_m2.alloc(static_cast<size_t>(kMaxBlocks) * kQsaZsFp16RowBytes);
    d_scores_ref.alloc(static_cast<size_t>(kMaxNq) * kMaxBlocks);   d_scores_ref.zero();
    d_scores_tiled.alloc(static_cast<size_t>(kMaxNq) * kMaxBlocks); d_scores_tiled.zero();
    d_steps.alloc(static_cast<size_t>(kMaxNq) * kStepCount);
    d_ids_ref.alloc(static_cast<size_t>(kMaxNq) * kCap);            d_ids_ref.zero();
    d_ids_tiled.alloc(static_cast<size_t>(kMaxNq) * kCap);          d_ids_tiled.zero();

    if (!cuda::qsa_zs_quantize_fp32_to_inplace(d_pooled_fp32.ptr, d_pooled_m1.ptr, kMaxBlocks, kQsaZsInt8KGrp32, stream) ||
        !cuda::qsa_zs_quantize_fp32_to_inplace(d_pooled_fp32.ptr, d_pooled_m2.ptr, kMaxBlocks, kQsaZsFp16, stream)) {
        std::fprintf(stderr, "FAIL Suite 5: quantize_fp32_to_inplace failed\n");
        CK(cudaStreamDestroy(stream));
        return false;
    }
    CK(cudaStreamSynchronize(stream));
    d_pooled_fp32.free_buf();

    const std::vector<int> nq_list = fast_san
        ? std::vector<int>{16, 32, 63}
        : std::vector<int>{16, 32, 63, 64, 128, 256};
    const std::vector<int64_t> reach_list = fast_san
        ? std::vector<int64_t>{1, 37, 1024}
        : std::vector<int64_t>{1, 37, 1024, 8192, 16384, 32768, 48500};
    const int expected_cases = static_cast<int>(nq_list.size() * reach_list.size());

    bool all_ok = true;
    for (int mode : {int(kQsaZsInt8KGrp32), int(kQsaZsFp16)}) {
        const auto* pooled_ptr = reinterpret_cast<const float*>(mode == kQsaZsFp16 ? d_pooled_m2.ptr : d_pooled_m1.ptr);
        cuda::qsa_zs_register_inplace(pooled_ptr, kMaxBlocks, -1, mode);

        float worst_abs = 0.0f;
        int topk_mismatches = 0;
        int checked_cases = 0;

        for (int nq : nq_list) {
            for (int64_t reach : reach_list) {
                const int64_t mb = reach + 1;
                std::vector<int32_t> h_st(static_cast<size_t>(nq) * kStepCount, 0);
                for (int q = 0; q < nq; ++q) {
                    // Causal varying n_kv across the prefill chunk + odd tail cells (reach == 1 includes n_bid==0!)
                    int64_t nkv = 0;
                    if (reach == 1) {
                        nkv = (q == 0) ? 2 : (4 + (q % 3));
                    } else {
                        const int64_t base_nkv = std::max<int64_t>(1, (reach - std::min<int64_t>(reach, nq / 4)) * kR);
                        nkv = std::min<int64_t>(reach * kR + 3, base_nkv + q);
                    }
                    fill_step(h_st.data() + static_cast<size_t>(q) * kStepCount, nkv);
                }
                CK(cudaMemcpy(d_steps.ptr, h_st.data(), h_st.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                const size_t sc_elems = static_cast<size_t>(nq) * static_cast<size_t>(mb);
                CK(cudaMemsetAsync(d_scores_ref.ptr, 0, sc_elems * sizeof(float), stream));
                CK(cudaMemsetAsync(d_scores_tiled.ptr, 0, sc_elems * sizeof(float), stream));

                // Baseline live try_qsa_zs_block_scores_single (STRATA_QSA_ZS_PF_TILED=0)
                set_pf_tiled_env(false);
                if (!cuda::try_qsa_zs_block_scores_single(pooled_ptr, d_dead.ptr, d_q.ptr, d_steps.ptr,
                                                          nq, mb, s, d_scores_ref.ptr, stream)) {
                    std::fprintf(stderr, "FAIL Suite 5: ref try_qsa_zs_block_scores_single failed\n");
                    all_ok = false; break;
                }
                qsa_block_topk(d_scores_ref.ptr, d_steps.ptr, nq, mb, kCap, s, d_ids_ref.ptr, stream);

                // Tiled QM=32 scorer (STRATA_QSA_ZS_PF_TILED=1)
                set_pf_tiled_env(true);
                if (!cuda::try_qsa_zs_block_scores_single(pooled_ptr, d_dead.ptr, d_q.ptr, d_steps.ptr,
                                                          nq, mb, s, d_scores_tiled.ptr, stream)) {
                    std::fprintf(stderr, "FAIL Suite 5: tiled try_qsa_zs_block_scores_single failed\n");
                    all_ok = false; break;
                }
                qsa_block_topk(d_scores_tiled.ptr, d_steps.ptr, nq, mb, kCap, s, d_ids_tiled.ptr, stream);
                CK(cudaStreamSynchronize(stream));

                std::vector<float> h_ref(sc_elems), h_got(sc_elems);
                CK(cudaMemcpy(h_ref.data(), d_scores_ref.ptr, sc_elems * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_got.data(), d_scores_tiled.ptr, sc_elems * sizeof(float), cudaMemcpyDeviceToHost));

                float case_max_abs = 0.0f;
                for (int q = 0; q < nq; ++q) {
                    const int nbid = std::min<int>(h_st[static_cast<size_t>(q) * kStepCount + kStepNBid], static_cast<int>(mb));
                    const int check_lim = std::min<int>(nbid + 1, static_cast<int>(mb));
                    for (int b = 0; b < check_lim; ++b) {
                        const size_t idx = static_cast<size_t>(q) * static_cast<size_t>(mb) + b;
                        const float diff = std::fabs(h_ref[idx] - h_got[idx]);
                        if (!(diff <= 1e-5f)) {
                            std::fprintf(stderr, "FAIL Suite 5 (mode=%d nq=%d reach=%lld q=%d b=%d/%d): ref=%.7g got=%.7g diff=%.7g\n",
                                         mode, nq, (long long) reach, q, b, nbid, h_ref[idx], h_got[idx], diff);
                            all_ok = false;
                            break;
                        }
                        if (diff > case_max_abs) case_max_abs = diff;
                    }
                    if (!all_ok) break;
                }
                if (case_max_abs > worst_abs) worst_abs = case_max_abs;

                std::vector<int32_t> id_ref(static_cast<size_t>(nq) * kCap), id_got(static_cast<size_t>(nq) * kCap);
                CK(cudaMemcpy(id_ref.data(), d_ids_ref.ptr, id_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(id_got.data(), d_ids_tiled.ptr, id_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int q = 0; q < nq; ++q) {
                    const int w = h_st[static_cast<size_t>(q) * kStepCount + kStepWidth];
                    if (std::memcmp(id_ref.data() + static_cast<size_t>(q) * kCap,
                                    id_got.data() + static_cast<size_t>(q) * kCap,
                                    static_cast<size_t>(w) * sizeof(int32_t)) != 0) {
                        ++topk_mismatches;
                    }
                }
                ++checked_cases;
                if (!all_ok) break;
            }
            if (!all_ok) break;
        }

        const bool can_ok = d_scores_tiled.check_canaries("s5_scores_tiled") &&
                            d_scores_ref.check_canaries("s5_scores_ref") &&
                            (mode == kQsaZsFp16 ? d_pooled_m2.check_canaries("s5_m2") : d_pooled_m1.check_canaries("s5_m1"));
        const bool mode_ok = all_ok && can_ok && (worst_abs <= 1e-5f) && (topk_mismatches == 0);
        std::printf("  Mode %d (%s): %d/%d shapes | max_abs=%.3e (<=1e-5) | topk_mismatches=%d | canaries=%d -> %s\n",
                    mode, mode == kQsaZsFp16 ? "FP16 256B" : "INT8 144B",
                    checked_cases, expected_cases, worst_abs, topk_mismatches, int(can_ok), mode_ok ? "PASS" : "FAIL");
        all_ok = all_ok && mode_ok;

        if (run_bench && mode_ok) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
            constexpr size_t kFlushU4 = (96u << 20) / sizeof(uint4);
            uint4* d_flush = nullptr;
            CK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));
            for (int64_t reach : {int64_t(8192), int64_t(32768), int64_t(48500)}) {
                const int nq = 256;
                const int64_t mb = reach + 1;
                std::vector<int32_t> h_st(static_cast<size_t>(nq) * kStepCount, 0);
                for (int q = 0; q < nq; ++q) fill_step(h_st.data() + static_cast<size_t>(q) * kStepCount, reach * kR + 2);
                CK(cudaMemcpy(d_steps.ptr, h_st.data(), h_st.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                auto measure_us = [&](bool tiled) {
                    set_pf_tiled_env(tiled);
                    for (int w = 0; w < 2; ++w)
                        (void) cuda::try_qsa_zs_block_scores_single(pooled_ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, nq, mb, s, d_scores_tiled.ptr, stream);
                    CK(cudaStreamSynchronize(stream));
                    std::vector<float> times;
                    for (int it = 0; it < 9; ++it) {
                        l2_flush_kernel<<<static_cast<unsigned>((kFlushU4 + 255) / 256), 256, 0, stream>>>(d_flush, kFlushU4, static_cast<uint32_t>(it));
                        CK(cudaEventRecord(ev0, stream));
                        (void) cuda::try_qsa_zs_block_scores_single(pooled_ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, nq, mb, s, d_scores_tiled.ptr, stream);
                        CK(cudaEventRecord(ev1, stream));
                        CK(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        CK(cudaEventElapsedTime(&ms, ev0, ev1));
                        times.push_back(ms * 1000.0f);
                    }
                    std::sort(times.begin(), times.end());
                    return times[times.size() / 2];
                };
                const float ref_us   = measure_us(false);
                const float tiled_us = measure_us(true);
                std::printf("    Bench Mode %d nq=256 reach=%5lld (%3lldK ctx): pair=%.1f us -> QM32=%.1f us (%.2fx speedup)\n",
                            mode, (long long) reach, (long long) (reach * 4 / 1024), ref_us, tiled_us, ref_us / tiled_us);
            }
            CK(cudaFree(d_flush));
            CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
        }

        cuda::qsa_zs_unregister_inplace(pooled_ptr);
    }

    set_pf_tiled_env(false);
    CK(cudaStreamDestroy(stream));
    return all_ok;
}

bool test_suite6_pf_fused_topk_parity_and_bench(bool run_bench, bool fast_san) {
    std::printf("\n[Suite 6] Zero-DRAM-Scores Fused Prefill Top-K (`STRATA_QSA_ZS_PF_FUSED_TOPK=1`) 0-ULP Parity & Cold-L2\n");
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const auto s = make_shapes();
    constexpr int kCap = 2051;
    const int64_t max_reach = fast_san ? 4096 : 32768;
    const int64_t max_mb    = max_reach + 2;
    const int     max_nq    = fast_san ? 64 : 2048;

    std::mt19937 rng(66066u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_pooled(static_cast<size_t>(max_mb) * kD);
    std::vector<float> h_dead(kD);
    std::vector<float> h_q(static_cast<size_t>(max_nq) * kH * kD);
    for (auto& v : h_pooled) v = nd(rng);
    for (auto& v : h_dead)   v = nd(rng);
    for (auto& v : h_q)      v = nd(rng);

    GuardedBuf<float> d_pooled_fp32, d_dead, d_q;
    GuardedBuf<uint8_t> d_pooled_m1, d_pooled_m2;
    GuardedBuf<int32_t> d_steps, d_ids_ref, d_ids_got;
    d_pooled_fp32.alloc(h_pooled.size());
    d_dead.alloc(h_dead.size());
    d_q.alloc(h_q.size());
    d_pooled_m1.alloc(static_cast<size_t>(max_mb) * kQsaZsInt8RowBytes);
    d_pooled_m2.alloc(static_cast<size_t>(max_mb) * kQsaZsFp16RowBytes);
    d_steps.alloc(static_cast<size_t>(max_nq) * kStepCount);
    d_ids_ref.alloc(static_cast<size_t>(max_nq) * kCap);
    d_ids_got.alloc(static_cast<size_t>(max_nq) * kCap);
    d_pooled_fp32.upload(h_pooled);
    d_dead.upload(h_dead);
    d_q.upload(h_q);

    CK(cuda::qsa_zs_quantize_fp32_to_inplace(d_pooled_fp32.ptr, d_pooled_m1.ptr, max_mb, kQsaZsInt8KGrp32, stream) ? cudaSuccess : cudaErrorUnknown);
    CK(cuda::qsa_zs_quantize_fp32_to_inplace(d_pooled_fp32.ptr, d_pooled_m2.ptr, max_mb, kQsaZsFp16, stream) ? cudaSuccess : cudaErrorUnknown);

    // Caller-owned scratch matching m.sel_scores (`256 * max_mb * 4 B`, zero extra VRAM!).
    const size_t scratch_bytes = static_cast<size_t>(256) * static_cast<size_t>(max_mb) * sizeof(float);
    GuardedBuf<float> d_scratch;
    d_scratch.alloc(scratch_bytes / sizeof(float));

    auto set_pf_tiled = [](bool on) {
        setenv("STRATA_QSA_ZS_PF_TILED", on ? "1" : "0", 1);
        strata::agx::reset_env_for_tests();
    };
    set_pf_tiled(true);

    bool all_ok = true;
    const std::vector<int> nq_list = fast_san ? std::vector<int>{16, 33} : std::vector<int>{16, 33, 256};
    const std::vector<int64_t> reach_list = fast_san ? std::vector<int64_t>{1024, 4096} : std::vector<int64_t>{1024, 8192};

    for (int mode : {kQsaZsInt8KGrp32, kQsaZsFp16}) {
        float* pooled_ptr = reinterpret_cast<float*>(mode == kQsaZsFp16 ? d_pooled_m2.ptr : d_pooled_m1.ptr);
        cuda::qsa_zs_register_inplace(pooled_ptr, max_mb, 0, mode);

        int checked = 0, mismatches = 0;
        for (int nq : nq_list) {
            for (int64_t reach : reach_list) {
                const int64_t mb = reach + 2;
                std::vector<int32_t> h_st(static_cast<size_t>(nq) * kStepCount, 0);
                for (int q = 0; q < nq; ++q) {
                    // Mix short n_kv <= 2048, exact multiples, and partial tail blocks mod 4 in {0,1,2,3}!
                    const int64_t nkv = (q == 0) ? 1024 : ((reach - (q % 13)) * kR + (q % 4));
                    fill_step(h_st.data() + static_cast<size_t>(q) * kStepCount, nkv);
                }
                CK(cudaMemcpy(d_steps.ptr, h_st.data(), h_st.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemsetAsync(d_ids_ref.ptr, 0xFF, static_cast<size_t>(nq) * kCap * sizeof(int32_t), stream));
                CK(cudaMemsetAsync(d_ids_got.ptr, 0xFF, static_cast<size_t>(nq) * kCap * sizeof(int32_t), stream));

                // Reference: tiled scores + real upstream qsa_block_topk (chunked by 256 if needed).
                const bool ok_sc = cuda::try_qsa_zs_block_scores_single(
                    pooled_ptr, d_dead.ptr, d_q.ptr, d_steps.ptr, nq, mb, s, d_scratch.ptr, stream, reach);
                qsa_block_topk(d_scratch.ptr, d_steps.ptr, nq, mb, kCap, s, d_ids_ref.ptr, stream, reach);

                // Candidate: 0-DRAM-scores fused 2-pass prefill Top-K reusing d_scratch!
                const bool ok_fz = cuda::qsa_zs_pf_fused_select_direct_agx(
                    pooled_ptr, mode, d_dead.ptr, d_q.ptr, d_steps.ptr, nq, mb, kCap,
                    d_ids_got.ptr, d_scratch.ptr, scratch_bytes, reach, stream);
                CK(cudaStreamSynchronize(stream));

                std::vector<int32_t> id_ref(static_cast<size_t>(nq) * kCap), id_got(static_cast<size_t>(nq) * kCap);
                CK(cudaMemcpy(id_ref.data(), d_ids_ref.ptr, id_ref.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(id_got.data(), d_ids_got.ptr, id_got.size() * 4, cudaMemcpyDeviceToHost));
                for (int q = 0; q < nq; ++q) {
                    const int w = std::min(h_st[static_cast<size_t>(q) * kStepCount + kStepNKv],
                                           h_st[static_cast<size_t>(q) * kStepCount + kStepWidth]);
                    if (std::memcmp(id_ref.data() + static_cast<size_t>(q) * kCap,
                                    id_got.data() + static_cast<size_t>(q) * kCap,
                                    static_cast<size_t>(w) * sizeof(int32_t)) != 0) {
                        ++mismatches;
                    }
                }
                if (!ok_sc || !ok_fz) all_ok = false;
                ++checked;
            }
        }

        // Adversarial tie storms: Path B (all-zero > 1536 blocks) & Path C (constant positive single-bin > 1536 blocks).
        if (mode == kQsaZsInt8KGrp32) {
            constexpr int64_t kAdvReach = 2560;  // > 1536 cut-bin cap!
            constexpr int64_t kAdvMb    = kAdvReach + 2;
            constexpr int kAdvNq        = 32;
            std::vector<float> h_zero_k(static_cast<size_t>(kAdvMb) * kD, 0.0f);
            std::vector<float> h_const_k(static_cast<size_t>(kAdvMb) * kD, 0.25f);
            std::vector<float> h_pos_q(static_cast<size_t>(kAdvNq) * kH * kD, 0.25f);
            for (int b = 0; b < kAdvReach; ++b) {
                // Slight perturbation inside same 10-bit positive bin to trigger Path C (eq_min != eq_max, eq_cnt > 1536)!
                h_const_k[static_cast<size_t>(b) * kD] = 0.25f + static_cast<float>(b % 7) * 1e-4f;
            }
            GuardedBuf<float> d_adv_fp32, d_adv_q;
            GuardedBuf<uint8_t> d_adv_i8;
            d_adv_fp32.alloc(h_zero_k.size());
            d_adv_q.alloc(h_pos_q.size());
            d_adv_i8.alloc(static_cast<size_t>(kAdvMb) * kQsaZsInt8RowBytes);
            d_adv_q.upload(h_pos_q);
            std::vector<int32_t> h_st(static_cast<size_t>(kAdvNq) * kStepCount, 0);
            for (int q = 0; q < kAdvNq; ++q) fill_step(h_st.data() + static_cast<size_t>(q) * kStepCount, kAdvReach * kR + (q % 4));
            CK(cudaMemcpy(d_steps.ptr, h_st.data(), h_st.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            for (int storm = 0; storm < 2; ++storm) {
                d_adv_fp32.upload(storm == 0 ? h_zero_k : h_const_k);
                CK(cuda::qsa_zs_quantize_fp32_to_inplace(d_adv_fp32.ptr, d_adv_i8.ptr, kAdvMb, kQsaZsInt8KGrp32, stream) ? cudaSuccess : cudaErrorUnknown);
                float* adv_ptr = reinterpret_cast<float*>(d_adv_i8.ptr);
                cuda::qsa_zs_register_inplace(adv_ptr, kAdvMb, 0, kQsaZsInt8KGrp32);
                const bool ok_sc = cuda::try_qsa_zs_block_scores_single(
                    adv_ptr, d_dead.ptr, d_adv_q.ptr, d_steps.ptr, kAdvNq, kAdvMb, s, d_scratch.ptr, stream, kAdvReach);
                qsa_block_topk(d_scratch.ptr, d_steps.ptr, kAdvNq, kAdvMb, kCap, s, d_ids_ref.ptr, stream, kAdvReach);
                const bool ok_fz = cuda::qsa_zs_pf_fused_select_direct_agx(
                    adv_ptr, kQsaZsInt8KGrp32, d_dead.ptr, d_adv_q.ptr, d_steps.ptr, kAdvNq, kAdvMb, kCap,
                    d_ids_got.ptr, d_scratch.ptr, scratch_bytes, kAdvReach, stream);
                CK(cudaStreamSynchronize(stream));
                cuda::qsa_zs_unregister_inplace(adv_ptr);
                std::vector<int32_t> id_ref(static_cast<size_t>(kAdvNq) * kCap), id_got(static_cast<size_t>(kAdvNq) * kCap);
                CK(cudaMemcpy(id_ref.data(), d_ids_ref.ptr, id_ref.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(id_got.data(), d_ids_got.ptr, id_got.size() * 4, cudaMemcpyDeviceToHost));
                int adv_mm = 0;
                for (int q = 0; q < kAdvNq; ++q) {
                    const int w = h_st[static_cast<size_t>(q) * kStepCount + kStepWidth];
                    if (std::memcmp(id_ref.data() + static_cast<size_t>(q) * kCap,
                                    id_got.data() + static_cast<size_t>(q) * kCap,
                                    static_cast<size_t>(w) * sizeof(int32_t)) != 0) ++adv_mm;
                }
                if (!ok_sc || !ok_fz || adv_mm != 0) all_ok = false;
                std::printf("  Adversarial %s storm (reach=%lld, nq=%d): mismatches=%d -> %s\n",
                            storm == 0 ? "Path-B all-zero" : "Path-C single-bin",
                            (long long) kAdvReach, kAdvNq, adv_mm, (ok_sc && ok_fz && adv_mm == 0) ? "PASS" : "FAIL");
            }
        }

        const bool can_ok = d_ids_got.check_canaries("s6_ids_got") && d_scratch.check_canaries("s6_scratch");
        const bool mode_ok = all_ok && can_ok && (mismatches == 0);
        std::printf("  Mode %d (%s): %d shapes | topk_0ulp_mismatches=%d | canaries=%d -> %s\n",
                    mode, mode == kQsaZsFp16 ? "FP16 256B" : "INT8 144B",
                    checked, mismatches, int(can_ok), mode_ok ? "PASS" : "FAIL");
        all_ok = all_ok && mode_ok;

        if (run_bench && mode_ok && mode == kQsaZsInt8KGrp32) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
            constexpr size_t kFlushU4 = (96u << 20) / sizeof(uint4);
            uint4* d_flush = nullptr;
            CK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));
            const int nq = 2048;
            const int64_t reach = 32768;
            const int64_t mb = reach + 2;
            std::vector<int32_t> h_st(static_cast<size_t>(nq) * kStepCount, 0);
            for (int q = 0; q < nq; ++q) fill_step(h_st.data() + static_cast<size_t>(q) * kStepCount, reach * kR + 2);
            CK(cudaMemcpy(d_steps.ptr, h_st.data(), h_st.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            auto bench_fn = [&](auto fn) {
                for (int w = 0; w < 2; ++w) fn();
                CK(cudaStreamSynchronize(stream));
                std::vector<float> ts;
                for (int it = 0; it < 7; ++it) {
                    l2_flush_kernel<<<static_cast<unsigned>((kFlushU4 + 255) / 256), 256, 0, stream>>>(d_flush, kFlushU4, static_cast<uint32_t>(it));
                    CK(cudaEventRecord(ev0, stream));
                    fn();
                    CK(cudaEventRecord(ev1, stream));
                    CK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CK(cudaEventElapsedTime(&ms, ev0, ev1));
                    ts.push_back(ms * 1000.0f);
                }
                std::sort(ts.begin(), ts.end());
                return ts[ts.size() / 2];
            };

            const float base_us = bench_fn([&] {
                for (int t0 = 0; t0 < nq; t0 += 256) {
                    (void) cuda::try_qsa_zs_block_scores_single(
                        pooled_ptr, d_dead.ptr, d_q.ptr + static_cast<size_t>(t0) * kH * kD,
                        d_steps.ptr + static_cast<size_t>(t0) * kStepCount, 256, mb, s, d_scratch.ptr, stream, reach);
                    qsa_block_topk(d_scratch.ptr, d_steps.ptr + static_cast<size_t>(t0) * kStepCount,
                                   256, mb, kCap, s, d_ids_ref.ptr + static_cast<size_t>(t0) * kCap, stream, reach);
                }
            });
            const float fused_us = bench_fn([&] {
                (void) cuda::qsa_zs_pf_fused_select_direct_agx(
                    pooled_ptr, kQsaZsInt8KGrp32, d_dead.ptr, d_q.ptr, d_steps.ptr, nq, mb, kCap,
                    d_ids_got.ptr, d_scratch.ptr, scratch_bytes, reach, stream);
            });
            std::printf("    Bench 131K (nq=2048, reach=32768, INT8 144B): scores+topk=%.1f us -> fused=%.1f us (%.2fx speedup, -%.2f ms/3L)\n",
                        base_us, fused_us, base_us / std::max(0.1f, fused_us), (base_us - fused_us) * 3.0f / 1000.0f);
            CK(cudaFree(d_flush));
            CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
        }
        cuda::qsa_zs_unregister_inplace(pooled_ptr);
    }

    set_pf_tiled(false);
    CK(cudaStreamDestroy(stream));
    return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    bool fast_san  = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-bench") run_bench = false;
        if (std::string(argv[i]) == "--sanitizer") { run_bench = false; fast_san = true; }
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("agx_qsa_indexer_tc_zs_gpu_test: skipped (no CUDA device)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== agx_qsa_indexer_tc_zs_gpu_test on %s (sm_%d%d) ===\n", prop.name, prop.major, prop.minor);

    bool ok = true;
    ok = test_suite1_inplace_append_parity() && ok;
    if (!fast_san) {
        ok = test_suite2_and_3_262k_needles_and_graph() && ok;
    } else {
        std::printf("\n[Suite 2 & 3] Skipped (--sanitizer fast mode; covered by full memcheck run)\n");
    }
    if (run_bench) {
        ok = run_suite4_cold_l2_microbench() && ok;
    } else {
        std::printf("\n[Suite 4] Skipped (--no-bench)\n");
    }
    ok = test_suite5_pf_tiled_parity_and_bench(run_bench, fast_san) && ok;
    ok = test_suite6_pf_fused_topk_parity_and_bench(run_bench, fast_san) && ok;
    std::printf("\n=== agx_qsa_indexer_tc_zs_gpu_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
