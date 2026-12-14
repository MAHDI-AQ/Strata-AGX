// tests/core/qsa_frontier_zero_test.cpp
// Adversarial F1 falsifier + rolling advance zeroing + per-step MTP reject cleanse + bitwise parity
// for STRATA_QWEN4_FRONTIER_ZERO=1 (boot-zero + 256-token frontier guard band).
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef STRATA_Q4_OPT
int main() {
    std::printf("qsa_frontier_zero_test: SKIP (non-q4_lite build without STRATA_Q4_OPT)\n");
    return 77;
}
#else

namespace {

using namespace strata::core;
using namespace strata::kernels;

#define CK(expr)                                                                                      \
    do {                                                                                              \
        cudaError_t _e = (expr);                                                                      \
        if (_e != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,           \
                         cudaGetErrorString(_e));                                                     \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

#define REQUIRE(cond, msg)                                                                            \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);                      \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

float det_val(uint64_t seed) {
    uint64_t x = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    const int32_t v = (int32_t) ((x >> 40) & 0xFFFF) - 32768;
    return (float) v * (1.0f / 16384.0f);
}

struct OwnedQsa {
    void* arena = nullptr;
    QsaState st{};
    uint64_t bytes = 0;

    void init(const ModelGeometry& g, int64_t max_cells, const QsaState* share_rope = nullptr) {
        bytes = qsa_state_bytes(g, max_cells, /*with_rope=*/share_rope == nullptr, /*ring_cells=*/0);
        CK(cudaMalloc(&arena, (size_t) bytes));
        REQUIRE(qsa_state_init(g, max_cells, arena, st, share_rope, 0) > 0, "qsa_state_init failed");
    }

    ~OwnedQsa() {
        if (st.host_step) cudaFreeHost(st.host_step);
        if (st.host_pos) cudaFreeHost(st.host_pos);
        if (arena) cudaFree(arena);
    }
};

// Poison an entire Q4_0 KV pool with 0x7e00 (FP16 Quiet-NaN) in every block_q4_0.d and 0xFF nibbles.
void poison_q4_pool_nan(uint8_t* dev_pool, size_t n_rows, int head_dim, cudaStream_t cs) {
    const size_t row_bytes = (size_t) kv_q4_bytes_per_head(head_dim);
    const int n_blks = head_dim / QK4_0;
    std::vector<uint8_t> h(n_rows * row_bytes, 0xFF);
    for (size_t r = 0; r < n_rows; ++r) {
        block_q4_0* b = reinterpret_cast<block_q4_0*>(h.data() + r * row_bytes);
        for (int k = 0; k < n_blks; ++k) b[k].d = 0x7e00u;  // IEEE-754 FP16 Quiet-NaN
    }
    CK(cudaMemcpyAsync(dev_pool, h.data(), h.size(), cudaMemcpyHostToDevice, cs));
}

// Poison idx_pooled with alternating Quiet-NaN and large positive finite stale scores (+123.0f).
void poison_idx_pooled(const QsaState& st, const QsaShapes& s, cudaStream_t cs) {
    const size_t n = (size_t) st.idx_pooled_rows * (size_t) s.idx_dim;
    if (st.idx_pooled_fp16) {
        std::vector<uint16_t> h(n);
        for (size_t i = 0; i < n; ++i) {
            h[i] = ((i / (size_t) s.idx_dim) & 1u) ? 0x7e00u : 0x57b0u;  // QNaN or +123.0h
        }
        CK(cudaMemcpyAsync(st.idx_pooled, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice, cs));
    } else {
        std::vector<uint32_t> h(n);
        const float pos_stale = 123.0f;
        uint32_t pos_bits = 0;
        std::memcpy(&pos_bits, &pos_stale, 4);
        for (size_t i = 0; i < n; ++i) {
            h[i] = ((i / (size_t) s.idx_dim) & 1u) ? 0x7fc00000u : pos_bits;
        }
        CK(cudaMemcpyAsync(st.idx_pooled, h.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice, cs));
    }
}

void check_kv_cell_bitwise_eq(const QsaState& a, const QsaState& b, const QsaShapes& s, int64_t cell,
                              const char* tag) {
    const size_t row_bytes = (size_t) kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t p = cell / s.page_size;
    const int64_t off = cell % s.page_size;
    std::vector<uint8_t> ha(row_bytes), hb(row_bytes);
    for (int64_t h = 0; h < s.n_head_kv; ++h) {
        const size_t row = (size_t) ((p * s.n_head_kv + h) * s.page_size + off);
        CK(cudaMemcpy(ha.data(), a.k_q4 + row * row_bytes, row_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b.k_q4 + row * row_bytes, row_bytes, cudaMemcpyDeviceToHost));
        REQUIRE(std::memcmp(ha.data(), hb.data(), row_bytes) == 0, tag);
        CK(cudaMemcpy(ha.data(), a.v_q4 + row * row_bytes, row_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b.v_q4 + row * row_bytes, row_bytes, cudaMemcpyDeviceToHost));
        REQUIRE(std::memcmp(ha.data(), hb.data(), row_bytes) == 0, tag);
    }
}

void check_kv_range_all_zero(const QsaState& st, const QsaShapes& s, int64_t c0, int64_t c1, const char* tag) {
    const size_t row_bytes = (size_t) kv_q4_bytes_per_head((int) s.head_dim);
    std::vector<uint8_t> hk(row_bytes), hv(row_bytes);
    for (int64_t cell = c0; cell < c1; ++cell) {
        const int64_t p = cell / s.page_size;
        const int64_t off = cell % s.page_size;
        for (int64_t h = 0; h < s.n_head_kv; ++h) {
            const size_t row = (size_t) ((p * s.n_head_kv + h) * s.page_size + off);
            CK(cudaMemcpy(hk.data(), st.k_q4 + row * row_bytes, row_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), st.v_q4 + row * row_bytes, row_bytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < row_bytes; ++i) {
                if (hk[i] != 0 || hv[i] != 0) {
                    std::fprintf(stderr, "FAIL %s: non-zero byte at cell=%lld h=%lld off=%zu (k=%02x v=%02x)\n",
                                 tag, (long long) cell, (long long) h, i, hk[i], hv[i]);
                    std::exit(1);
                }
            }
        }
    }
}

void check_idx_pooled_row_eq(const QsaState& a, const QsaState& b, const QsaShapes& s, int64_t row, const char* tag) {
    REQUIRE(a.idx_pooled_fp16 == b.idx_pooled_fp16, tag);
    const size_t row_bytes = (size_t) s.idx_dim * (a.idx_pooled_fp16 ? 2 : 4);
    std::vector<uint8_t> ha(row_bytes), hb(row_bytes);
    CK(cudaMemcpy(ha.data(), reinterpret_cast<const uint8_t*>(a.idx_pooled) + (size_t) row * row_bytes,
                  row_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), reinterpret_cast<const uint8_t*>(b.idx_pooled) + (size_t) row * row_bytes,
                  row_bytes, cudaMemcpyDeviceToHost));
    REQUIRE(std::memcmp(ha.data(), hb.data(), row_bytes) == 0, tag);
}

void check_idx_pooled_rows_zero(const QsaState& st, const QsaShapes& s, int64_t r0, int64_t r1, const char* tag) {
    const size_t row_bytes = (size_t) s.idx_dim * (st.idx_pooled_fp16 ? 2 : 4);
    std::vector<uint8_t> buf((size_t) (r1 - r0) * row_bytes);
    CK(cudaMemcpy(buf.data(), reinterpret_cast<const uint8_t*>(st.idx_pooled) + (size_t) r0 * row_bytes,
                  buf.size(), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < buf.size(); ++i) {
        if (buf[i] != 0) {
            std::fprintf(stderr, "FAIL %s: non-zero idx_pooled byte at rel_row=%zu byte=%zu\n",
                         tag, i / row_bytes, i % row_bytes);
            std::exit(1);
        }
    }
}

struct StepScratch {
    float* d_gamma = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_idx_raw = nullptr;
    float* d_q = nullptr;
    float* d_q_idx = nullptr;
    float* d_scores_ref = nullptr;
    float* d_scores_test = nullptr;
    int32_t* d_ids_ref = nullptr;
    int32_t* d_ids_test = nullptr;
    float* d_attn_ref = nullptr;
    float* d_attn_test = nullptr;
    float* d_attn_scratch = nullptr;
    int32_t* d_steps = nullptr;
    int64_t max_blocks = 0;
    int64_t cap = 0;

    void init(const QsaShapes& s, int64_t max_cells, int64_t max_nq) {
        max_blocks = max_cells / s.idx_block + 2;
        cap = qsa_selection_width(kTopkMaxCells, s);
        CK(cudaMalloc(&d_gamma, (size_t) s.idx_dim * sizeof(float)));
        std::vector<float> hg((size_t) s.idx_dim, 1.0f);
        CK(cudaMemcpy(d_gamma, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_k, (size_t) (max_cells * s.n_head_kv * s.head_dim) * sizeof(float)));
        CK(cudaMalloc(&d_v, (size_t) (max_cells * s.n_head_kv * s.head_dim) * sizeof(float)));
        CK(cudaMalloc(&d_idx_raw, (size_t) (max_cells * s.idx_dim) * sizeof(float)));
        CK(cudaMalloc(&d_q, (size_t) (max_nq * s.n_head * s.head_dim) * sizeof(float)));
        CK(cudaMalloc(&d_q_idx, (size_t) (max_nq * s.idx_n_head * s.idx_dim) * sizeof(float)));
        CK(cudaMalloc(&d_scores_ref, (size_t) (max_nq * max_blocks) * sizeof(float)));
        CK(cudaMalloc(&d_scores_test, (size_t) (max_nq * max_blocks) * sizeof(float)));
        CK(cudaMalloc(&d_ids_ref, (size_t) (max_nq * cap) * sizeof(int32_t)));
        CK(cudaMalloc(&d_ids_test, (size_t) (max_nq * cap) * sizeof(int32_t)));
        CK(cudaMalloc(&d_attn_ref, (size_t) (max_nq * s.n_head * s.head_dim) * sizeof(float)));
        CK(cudaMalloc(&d_attn_test, (size_t) (max_nq * s.n_head * s.head_dim) * sizeof(float)));
        const uint64_t sf = qsa_decode_attn_scratch_floats(cap, s);
        CK(cudaMalloc(&d_attn_scratch, (size_t) (max_nq * sf) * sizeof(float)));
        CK(cudaMalloc(&d_steps, (size_t) (max_nq * kStepCount) * sizeof(int32_t)));
    }

    ~StepScratch() {
        cudaFree(d_gamma); cudaFree(d_k); cudaFree(d_v); cudaFree(d_idx_raw);
        cudaFree(d_q); cudaFree(d_q_idx); cudaFree(d_scores_ref); cudaFree(d_scores_test);
        cudaFree(d_ids_ref); cudaFree(d_ids_test); cudaFree(d_attn_ref); cudaFree(d_attn_test);
        cudaFree(d_attn_scratch); cudaFree(d_steps);
    }
};

void fill_range_inputs(StepScratch& sc, const QsaShapes& s, int64_t pos0, int64_t n, uint64_t salt, cudaStream_t cs) {
    const size_t kv_n = (size_t) n * (size_t) s.n_head_kv * (size_t) s.head_dim;
    const size_t idx_n = (size_t) n * (size_t) s.idx_dim;
    std::vector<float> hk(kv_n), hv(kv_n), hr(idx_n);
    for (size_t i = 0; i < kv_n; ++i) {
        hk[i] = det_val(salt + (uint64_t) pos0 * 131071ULL + (uint64_t) i * 3ULL + 1ULL);
        hv[i] = det_val(salt + (uint64_t) pos0 * 131071ULL + (uint64_t) i * 3ULL + 2ULL);
    }
    for (size_t i = 0; i < idx_n; ++i) {
        hr[i] = det_val(salt + (uint64_t) pos0 * 65537ULL + (uint64_t) i * 5ULL + 7ULL);
    }
    CK(cudaMemcpyAsync(sc.d_k, hk.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice, cs));
    CK(cudaMemcpyAsync(sc.d_v, hv.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice, cs));
    CK(cudaMemcpyAsync(sc.d_idx_raw, hr.data(), idx_n * sizeof(float), cudaMemcpyHostToDevice, cs));
    fwht256_inplace_cuda(sc.d_k, n * s.n_head_kv, cs);
    fwht256_inplace_cuda(sc.d_v, n * s.n_head_kv, cs);
}

void verify_attn_and_select_bitwise(const QsaState& ref, const QsaState& test, StepScratch& sc, const QsaShapes& s,
                                    int64_t pos, int64_t nq, uint64_t salt, cudaStream_t cs, const char* tag) {
    std::vector<int32_t> hsteps((size_t) (nq * kStepCount), 0);
    for (int64_t q = 0; q < nq; ++q) {
        const int64_t p = pos - (nq - 1 - q);
        qsa_step_fill(hsteps.data() + q * kStepCount, p >= 0 ? p : 0, s);
    }
    CK(cudaMemcpyAsync(sc.d_steps, hsteps.data(), hsteps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs));

    const size_t q_n = (size_t) (nq * s.n_head * s.head_dim);
    const size_t qi_n = (size_t) (nq * s.idx_n_head * s.idx_dim);
    std::vector<float> hq(q_n), hqi(qi_n);
    for (size_t i = 0; i < q_n; ++i) hq[i] = det_val(salt + (uint64_t) pos * 997ULL + i * 7ULL);
    for (size_t i = 0; i < qi_n; ++i) hqi[i] = det_val(salt + (uint64_t) pos * 1009ULL + i * 11ULL);
    CK(cudaMemcpyAsync(sc.d_q, hq.data(), q_n * sizeof(float), cudaMemcpyHostToDevice, cs));
    CK(cudaMemcpyAsync(sc.d_q_idx, hqi.data(), qi_n * sizeof(float), cudaMemcpyHostToDevice, cs));

    CK(cudaMemsetAsync(sc.d_scores_ref, 0, (size_t) (nq * sc.max_blocks) * sizeof(float), cs));
    CK(cudaMemsetAsync(sc.d_scores_test, 0, (size_t) (nq * sc.max_blocks) * sizeof(float), cs));
    CK(cudaMemsetAsync(sc.d_ids_ref, 0, (size_t) (nq * sc.cap) * sizeof(int32_t), cs));
    CK(cudaMemsetAsync(sc.d_ids_test, 0, (size_t) (nq * sc.cap) * sizeof(int32_t), cs));

    qsa_block_scores(ref.idx_pooled, ref.idx_dead, sc.d_q_idx, sc.d_steps, nq, sc.max_blocks, s, sc.d_scores_ref, cs,
                     -1, ref.idx_pooled_fp16);
    qsa_block_scores(test.idx_pooled, test.idx_dead, sc.d_q_idx, sc.d_steps, nq, sc.max_blocks, s, sc.d_scores_test, cs,
                     -1, test.idx_pooled_fp16);

    qsa_block_topk(sc.d_scores_ref, sc.d_steps, nq, sc.max_blocks, sc.cap, s, sc.d_ids_ref, cs);
    qsa_block_topk(sc.d_scores_test, sc.d_steps, nq, sc.max_blocks, sc.cap, s, sc.d_ids_test, cs);

    qsa_decode_attn_batch(sc.d_q, qsa_attn_pools(ref), sc.d_ids_ref, sc.d_steps, sc.cap, s, sc.d_attn_scratch,
                          sc.d_attn_ref, nq, cs, nullptr, nullptr, /*rot_q=*/true, /*rot_out=*/true);
    qsa_decode_attn_batch(sc.d_q, qsa_attn_pools(test), sc.d_ids_test, sc.d_steps, sc.cap, s, sc.d_attn_scratch,
                          sc.d_attn_test, nq, cs, nullptr, nullptr, /*rot_q=*/true, /*rot_out=*/true);
    CK(cudaStreamSynchronize(cs));

    // Check valid block scores [0..n_bid] for each query bitwise
    std::vector<float> sref((size_t) (nq * sc.max_blocks)), stest((size_t) (nq * sc.max_blocks));
    CK(cudaMemcpy(sref.data(), sc.d_scores_ref, sref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(stest.data(), sc.d_scores_test, stest.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int64_t q = 0; q < nq; ++q) {
        const int64_t nbid = hsteps[(size_t) (q * kStepCount + kStepNBid)];
        for (int64_t b = 0; b <= nbid; ++b) {
            const float a = sref[(size_t) (q * sc.max_blocks + b)];
            const float c = stest[(size_t) (q * sc.max_blocks + b)];
            REQUIRE(std::isfinite(c), tag);
            if (std::memcmp(&a, &c, 4) != 0) {
                std::fprintf(stderr, "FAIL %s: score mismatch pos=%lld q=%lld b=%lld ref=%g test=%g\n",
                             tag, (long long) pos, (long long) q, (long long) b, a, c);
                std::exit(1);
            }
        }
    }

    // Check selected top-k ids bitwise
    std::vector<int32_t> iref((size_t) (nq * sc.cap)), itest((size_t) (nq * sc.cap));
    CK(cudaMemcpy(iref.data(), sc.d_ids_ref, iref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(itest.data(), sc.d_ids_test, itest.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int64_t q = 0; q < nq; ++q) {
        const int64_t width = hsteps[(size_t) (q * kStepCount + kStepWidth)];
        for (int64_t k = 0; k < width; ++k) {
            const int32_t a = iref[(size_t) (q * sc.cap + k)];
            const int32_t c = itest[(size_t) (q * sc.cap + k)];
            if (a != c) {
                std::fprintf(stderr, "FAIL %s: id mismatch pos=%lld q=%lld k=%lld ref=%d test=%d\n",
                             tag, (long long) pos, (long long) q, (long long) k, a, c);
                std::exit(1);
            }
        }
    }

    // Check attention output bitwise and finite
    std::vector<float> aref(q_n), atest(q_n);
    CK(cudaMemcpy(aref.data(), sc.d_attn_ref, q_n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(atest.data(), sc.d_attn_test, q_n * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < q_n; ++i) {
        if (!std::isfinite(atest[i]) || std::memcmp(&aref[i], &atest[i], 4) != 0) {
            std::fprintf(stderr, "FAIL %s: attn mismatch pos=%lld idx=%zu ref=%g test=%g\n",
                         tag, (long long) pos, i, aref[i], atest[i]);
            std::exit(1);
        }
    }
}

void run_f1_and_suite(bool run_bench) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("qsa_frontier_zero_test: SKIP (no CUDA device)\n");
        std::exit(77);
    }

    // Enable STRATA_QWEN4_FRONTIER_ZERO=1 BEFORE first qwen4_frontier_zero_enabled() call!
    setenv("STRATA_QWEN4_FRONTIER_ZERO", "1", 1);
    REQUIRE(qwen4_frontier_zero_enabled(), "STRATA_QWEN4_FRONTIER_ZERO=1 must be active");

    const ModelGeometry g = kCompiledGeometry;
    const QsaShapes s = qsa_shapes(g);
    qsa_set_kv_q4(true);

    cudaStream_t cs = nullptr;
    CK(cudaStreamCreate(&cs));

    const int64_t max_cells = 8192;
    const int64_t L_init = 4109;  // Non-256-aligned AND non-4-aligned (4109 % 4 == 1, 4109 % 256 == 13)
    const int64_t decode_steps = 512;

    OwnedQsa ref_o, test_o;
    ref_o.init(g, max_cells);
    test_o.init(g, max_cells, &ref_o.st);
    qsa_state_boot_zero(ref_o.st, g, cs);
    CK(cudaStreamSynchronize(cs));
    std::printf("INFO: idx_pooled_fp16=%d max_cells=%lld L_init=%lld\n",
                (int) test_o.st.idx_pooled_fp16, (long long) max_cells, (long long) L_init);

    StepScratch sc;
    sc.init(s, max_cells, 4);

    // =========================================================================
    // TEST 1 (F1): Pre-poisoned 0x7e00 Quiet-NaN + stale +123.0f tail falsifier
    // at L = 4,109 + 512 rolling decode steps crossing 256-tok boundaries
    // =========================================================================
    {
        const size_t total_kv_rows = (size_t) test_o.st.n_slots * (size_t) s.n_head_kv * (size_t) s.page_size;
        poison_q4_pool_nan(test_o.st.k_q4, total_kv_rows, (int) s.head_dim, cs);
        poison_q4_pool_nan(test_o.st.v_q4, total_kv_rows, (int) s.head_dim, cs);
        poison_idx_pooled(test_o.st, s, cs);
        std::vector<uint32_t> nan_tail((size_t) (s.idx_block - 1) * (size_t) s.idx_dim, 0x7fc00000u);
        CK(cudaMemcpyAsync(test_o.st.idx_tail, nan_tail.data(), nan_tail.size() * 4, cudaMemcpyHostToDevice, cs));
        test_o.st.dirty_hwm = max_cells;
        test_o.st.clean_frontier = 0;

        // Hydrate [0 .. L_init) identically into ref_o and test_o
        fill_range_inputs(sc, s, 0, L_init, 10001ULL, cs);
        kv_append_q4(ref_o.st.k_q4, ref_o.st.v_q4, ref_o.st.page_table, 0, L_init, sc.d_k, sc.d_v, s, cs);
        kv_append_q4(test_o.st.k_q4, test_o.st.v_q4, test_o.st.page_table, 0, L_init, sc.d_k, sc.d_v, s, cs);

        const QsaIndexerBuffers ib_ref{ref_o.st.idx_tail, ref_o.st.idx_dead, ref_o.st.idx_pooled,
                                       ref_o.st.idx_block_pos, ref_o.st.idx_pooled_fp16};
        const QsaIndexerBuffers ib_test{test_o.st.idx_tail, test_o.st.idx_dead, test_o.st.idx_pooled,
                                        test_o.st.idx_block_pos, test_o.st.idx_pooled_fp16};
        native_qsa_indexer_append_batch(sc.d_idx_raw, L_init, 0, 0, sc.d_gamma, 1e-6f, ib_ref, s, max_cells,
                                        rope_scaling(), cs);
        native_qsa_indexer_append_batch(sc.d_idx_raw, L_init, 0, 0, sc.d_gamma, 1e-6f, ib_test, s, max_cells,
                                        rope_scaling(), cs);

        // Apply frontier guard band at L = 4,109 preserving live idx_tail[0] (token 4,108)
        qsa_state_zero_frontier(test_o.st, g, L_init, cs, /*preserve_idx_tail=*/true, /*force_guard=*/true);
        CK(cudaStreamSynchronize(cs));

        // 1a. Live token 4,108 (in partial page 1027) MUST be preserved bitwise!
        check_kv_cell_bitwise_eq(ref_o.st, test_o.st, s, 4108, "F1 live cell 4108 preserved");
        // 1b. Guard band [4,109 .. 4,608) MUST be all zero (including sub-page cells 4109, 4110, 4111)!
        check_kv_range_all_zero(test_o.st, s, 4109, 4608, "F1 guard band [4109..4608) zeroed");
        // 1c. idx_pooled[1028 .. 1152] MUST be all zero, while idx_pooled[1027] == idx_dead is preserved!
        check_idx_pooled_rows_zero(test_o.st, s, 1028, 1153, "F1 idx_pooled guard rows zeroed");
        check_idx_pooled_row_eq(ref_o.st, test_o.st, s, 1027, "F1 spare row idx_pooled[1027] preserved");
        {
            std::vector<float> tr((size_t) s.idx_dim), tt((size_t) s.idx_dim);
            CK(cudaMemcpy(tr.data(), ref_o.st.idx_tail, tr.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tt.data(), test_o.st.idx_tail, tt.size() * 4, cudaMemcpyDeviceToHost));
            REQUIRE(std::memcmp(tr.data(), tt.data(), tr.size() * 4) == 0, "F1 live idx_tail[0] preserved");
        }

        // 1d. Verify immediately at L_init - 1 (pos = 4,108) with nq=1 and nq=4 (tests b < top guards!)
        verify_attn_and_select_bitwise(ref_o.st, test_o.st, sc, s, L_init - 1, 1, 20001ULL, cs, "F1 L=4109 nq=1");
        verify_attn_and_select_bitwise(ref_o.st, test_o.st, sc, s, L_init - 1, 4, 20002ULL, cs, "F1 L=4109 nq=4");

        // 1e. Run 512 rolling decode steps (4,109 -> 4,620), crossing 4,352 and 4,608 boundaries into poisoned tail!
        fill_range_inputs(sc, s, L_init, decode_steps, 30001ULL, cs);
        int32_t* d_pos_step = nullptr;
        CK(cudaMalloc(&d_pos_step, (size_t) kStepCount * sizeof(int32_t)));
        for (int64_t step = 0; step < decode_steps; ++step) {
            const int64_t pos = L_init + step;
            qsa_state_advance_frontier(test_o.st, g, pos + 1, cs);
            int32_t hs[kStepCount]{};
            qsa_step_fill(hs, pos, s);
            CK(cudaMemcpyAsync(d_pos_step, hs, sizeof(hs), cudaMemcpyHostToDevice, cs));

            const float* k_row = sc.d_k + (size_t) step * s.n_head_kv * s.head_dim;
            const float* v_row = sc.d_v + (size_t) step * s.n_head_kv * s.head_dim;
            const float* r_row = sc.d_idx_raw + (size_t) step * s.idx_dim;

            kv_append_q4_step(ref_o.st.k_q4, ref_o.st.v_q4, ref_o.st.page_table, d_pos_step, k_row, v_row, s, cs);
            kv_append_q4_step(test_o.st.k_q4, test_o.st.v_q4, test_o.st.page_table, d_pos_step, k_row, v_row, s, cs);
            native_qsa_indexer_append(r_row, d_pos_step + kStepPos, 0, sc.d_gamma, 1e-6f, ib_ref, s, max_cells,
                                      rope_scaling(), cs);
            native_qsa_indexer_append(r_row, d_pos_step + kStepPos, 0, sc.d_gamma, 1e-6f, ib_test, s, max_cells,
                                      rope_scaling(), cs);

            if (step < 8 || (pos >= 4348 && pos <= 4356) || (pos >= 4604 && pos <= 4620) || step == decode_steps - 1) {
                verify_attn_and_select_bitwise(ref_o.st, test_o.st, sc, s, pos, (step & 1) ? 4 : 1,
                                               40000ULL + (uint64_t) step, cs, "F1 rolling decode");
            }
        }
        CK(cudaFree(d_pos_step));
        std::printf("PASS [F1]: Pre-poisoned 0x7e00 QNaN tail at L=4109 + 512 decode steps bitwise identical\n");
    }

    // =========================================================================
    // TEST 2: Per-step MTP rejection cleanse [L_acc .. L_draft + 8) at L=4,109
    // =========================================================================
    {
        qsa_state_boot_zero(ref_o.st, g, cs);
        qsa_state_boot_zero(test_o.st, g, cs);
        fill_range_inputs(sc, s, 0, L_init, 50001ULL, cs);
        kv_append_q4(ref_o.st.k_q4, ref_o.st.v_q4, ref_o.st.page_table, 0, L_init, sc.d_k, sc.d_v, s, cs);
        kv_append_q4(test_o.st.k_q4, test_o.st.v_q4, test_o.st.page_table, 0, L_init, sc.d_k, sc.d_v, s, cs);
        const QsaIndexerBuffers ib_ref{ref_o.st.idx_tail, ref_o.st.idx_dead, ref_o.st.idx_pooled,
                                       ref_o.st.idx_block_pos, ref_o.st.idx_pooled_fp16};
        const QsaIndexerBuffers ib_test{test_o.st.idx_tail, test_o.st.idx_dead, test_o.st.idx_pooled,
                                        test_o.st.idx_block_pos, test_o.st.idx_pooled_fp16};
        native_qsa_indexer_append_batch(sc.d_idx_raw, L_init, 0, 0, sc.d_gamma, 1e-6f, ib_ref, s, max_cells,
                                        rope_scaling(), cs);
        native_qsa_indexer_append_batch(sc.d_idx_raw, L_init, 0, 0, sc.d_gamma, 1e-6f, ib_test, s, max_cells,
                                        rope_scaling(), cs);
        CK(cudaStreamSynchronize(cs));

        std::vector<float> tail_snap((size_t) (s.idx_block - 1) * (size_t) s.idx_dim);
        CK(cudaMemcpy(tail_snap.data(), test_o.st.idx_tail, tail_snap.size() * 4, cudaMemcpyDeviceToHost));

        // Draft 3 tokens 4,109..4,111 (L_draft = 4,112) on test_o ONLY -> completes block 1027 & overwrites pooled[1027]!
        fill_range_inputs(sc, s, L_init, 3, 60001ULL, cs);
        kv_append_q4(test_o.st.k_q4, test_o.st.v_q4, test_o.st.page_table, L_init, 3, sc.d_k, sc.d_v, s, cs);
        native_qsa_indexer_append_batch(sc.d_idx_raw, 3, L_init, 0, sc.d_gamma, 1e-6f, ib_test, s, max_cells,
                                        rope_scaling(), cs);

        // Reject back to L_acc = 4,109: restore tail_snap and run per-step MTP reject cleanse!
        CK(cudaMemcpyAsync(test_o.st.idx_tail, tail_snap.data(), tail_snap.size() * 4, cudaMemcpyHostToDevice, cs));
        qsa_state_cleanse_reject(test_o.st, g, /*L_acc=*/4109, /*L_draft=*/4112, cs);
        CK(cudaStreamSynchronize(cs));

        check_kv_cell_bitwise_eq(ref_o.st, test_o.st, s, 4108, "MTP reject live cell 4108 preserved");
        check_kv_range_all_zero(test_o.st, s, 4109, 4120, "MTP reject [4109..4120) zeroed");
        check_idx_pooled_rows_zero(test_o.st, s, 1028, 1031, "MTP reject idx_pooled[1028..1030] zeroed");
        check_idx_pooled_row_eq(ref_o.st, test_o.st, s, 1027,
                                "MTP reject spare row idx_pooled[1027] restored to idx_dead");

        fill_range_inputs(sc, s, L_init, 7, 70001ULL, cs);
        kv_append_q4(ref_o.st.k_q4, ref_o.st.v_q4, ref_o.st.page_table, L_init, 7, sc.d_k, sc.d_v, s, cs);
        kv_append_q4(test_o.st.k_q4, test_o.st.v_q4, test_o.st.page_table, L_init, 7, sc.d_k, sc.d_v, s, cs);
        native_qsa_indexer_append_batch(sc.d_idx_raw, 7, L_init, 0, sc.d_gamma, 1e-6f, ib_ref, s, max_cells,
                                        rope_scaling(), cs);
        native_qsa_indexer_append_batch(sc.d_idx_raw, 7, L_init, 0, sc.d_gamma, 1e-6f, ib_test, s, max_cells,
                                        rope_scaling(), cs);
        verify_attn_and_select_bitwise(ref_o.st, test_o.st, sc, s, L_init + 6, 4, 77777ULL, cs,
                                       "MTP reject + continue");
        std::printf("PASS [T2]: Per-step MTP reject cleanse [4109..4120) + idx_tail & spare row bitwise identical\n");
    }

    // =========================================================================
    // TEST 3: slot_dirty_hwm slim reset (L=0) + rolling advance (Request 1 -> Request 2)
    // =========================================================================
    {
        const size_t r1_cells = 6000;
        const size_t total_kv_rows = (size_t) test_o.st.n_slots * (size_t) s.n_head_kv * (size_t) s.page_size;
        CK(cudaMemsetAsync(test_o.st.k_q4, 0x3C, total_kv_rows * kv_q4_bytes_per_head((int) s.head_dim), cs));
        CK(cudaMemsetAsync(test_o.st.v_q4, 0x3C, total_kv_rows * kv_q4_bytes_per_head((int) s.head_dim), cs));
        poison_idx_pooled(test_o.st, s, cs);
        test_o.st.frontier_boot_zeroed = true;
        test_o.st.dirty_hwm = (int64_t) r1_cells;
        test_o.st.clean_frontier = max_cells;

        qsa_state_zero(test_o.st, g, cs);
        qsa_state_boot_zero(ref_o.st, g, cs);
        CK(cudaStreamSynchronize(cs));

        check_kv_range_all_zero(test_o.st, s, 0, 256, "T3 slim reset [0..256) zeroed");
        {
            const size_t row_bytes = (size_t) kv_q4_bytes_per_head((int) s.head_dim);
            const size_t row_2000 = (size_t) ((2000 / s.page_size) * s.n_head_kv * s.page_size);
            uint8_t byte_2000 = 0;
            CK(cudaMemcpy(&byte_2000, test_o.st.k_q4 + row_2000 * row_bytes, 1, cudaMemcpyDeviceToHost));
            REQUIRE(byte_2000 == 0x3C, "T3 slim reset must NOT touch cell 2000 (proves non-full memset)");
        }

        const QsaIndexerBuffers ib_ref{ref_o.st.idx_tail, ref_o.st.idx_dead, ref_o.st.idx_pooled,
                                       ref_o.st.idx_block_pos, ref_o.st.idx_pooled_fp16};
        const QsaIndexerBuffers ib_test{test_o.st.idx_tail, test_o.st.idx_dead, test_o.st.idx_pooled,
                                        test_o.st.idx_block_pos, test_o.st.idx_pooled_fp16};
        const int64_t chunks[3] = {512, 512, 476};  // total = 1500
        int64_t p0 = 0;
        for (int ci = 0; ci < 3; ++ci) {
            const int64_t cn = chunks[ci];
            qsa_state_advance_frontier(test_o.st, g, p0 + cn, cs);
            fill_range_inputs(sc, s, p0, cn, 80000ULL + (uint64_t) ci, cs);
            kv_append_q4(ref_o.st.k_q4, ref_o.st.v_q4, ref_o.st.page_table, p0, cn, sc.d_k, sc.d_v, s, cs);
            kv_append_q4(test_o.st.k_q4, test_o.st.v_q4, test_o.st.page_table, p0, cn, sc.d_k, sc.d_v, s, cs);
            native_qsa_indexer_append_batch(sc.d_idx_raw, cn, p0, 0, sc.d_gamma, 1e-6f, ib_ref, s, max_cells,
                                            rope_scaling(), cs);
            native_qsa_indexer_append_batch(sc.d_idx_raw, cn, p0, 0, sc.d_gamma, 1e-6f, ib_test, s, max_cells,
                                            rope_scaling(), cs);
            p0 += cn;
            verify_attn_and_select_bitwise(ref_o.st, test_o.st, sc, s, p0 - 1, 4, 85000ULL + (uint64_t) ci, cs,
                                           "T3 Request 2 rolling prefill");
        }
        std::printf("PASS [T3]: slot_dirty_hwm slim reset (L=0) + rolling advance [0..1500) bitwise identical\n");
    }

    // =========================================================================
    // TEST 4: Optional 512K full-pool vs frontier-zero CUDA event benchmark (--bench)
    // =========================================================================
    if (run_bench) {
        const int64_t ctx512k = 524288;
        OwnedQsa big;
        big.init(g, ctx512k);
        big.st.dirty_hwm = ctx512k;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));

        qsa_state_boot_zero(big.st, g, cs);
        big.st.dirty_hwm = ctx512k;
        qsa_state_zero_frontier(big.st, g, 0, cs, false, true);
        CK(cudaStreamSynchronize(cs));

        const int iters = 10;
        CK(cudaEventRecord(e0, cs));
        for (int i = 0; i < iters; ++i) qsa_state_boot_zero(big.st, g, cs);
        CK(cudaEventRecord(e1, cs));
        CK(cudaEventSynchronize(e1));
        float full_ms = 0.0f;
        CK(cudaEventElapsedTime(&full_ms, e0, e1));
        full_ms /= (float) iters;

        CK(cudaEventRecord(e0, cs));
        for (int i = 0; i < iters; ++i) {
            big.st.dirty_hwm = ctx512k;
            qsa_state_zero_frontier(big.st, g, 0, cs, false, true);
        }
        CK(cudaEventRecord(e1, cs));
        CK(cudaEventSynchronize(e1));
        float front0_ms = 0.0f;
        CK(cudaEventElapsedTime(&front0_ms, e0, e1));
        front0_ms /= (float) iters;

        CK(cudaEventRecord(e0, cs));
        for (int i = 0; i < iters; ++i) {
            big.st.dirty_hwm = ctx512k;
            qsa_state_zero_frontier(big.st, g, 4109, cs, true, true);
        }
        CK(cudaEventRecord(e1, cs));
        CK(cudaEventSynchronize(e1));
        float front4109_ms = 0.0f;
        CK(cudaEventElapsedTime(&front4109_ms, e0, e1));
        front4109_ms /= (float) iters;

        std::printf("BENCH [512K 1-layer Q4_0]: full_zero=%.3f ms, frontier(L=0)=%.4f ms (%.1fx), frontier(L=4109)=%.4f ms (%.1fx)\n",
                    full_ms, front0_ms, full_ms / (front0_ms > 1e-6f ? front0_ms : 1e-6f),
                    front4109_ms, full_ms / (front4109_ms > 1e-6f ? front4109_ms : 1e-6f));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }

    CK(cudaStreamDestroy(cs));
    std::printf("ALL qsa_frontier_zero_test CHECKS PASSED\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    }
    run_f1_and_suite(run_bench);
    return 0;
}
#endif
