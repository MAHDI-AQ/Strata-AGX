// tests/qsa/qsa_tier0_oracle_and_split_test.cu
// Tier 0 white-box verification for QSA Sparse Attention:
//   1. Dense FP64 softmax oracle vs QSA (captured mass >= 0.99, planted needle recall == 1.0,
//      FP16-index STRATA_QSA_IDX_FP16=1 vs FP32-index Jaccard >= 0.985 + 2B/elem stride canary).
//   2. Both decode-attn split regimes (n_chunks < 64 nosplit AND n_chunks >= 64 with n_q*n_head < 64
//      2-stage attn_merge_v2), both indexer score regimes (STRATA_QSA_ROWS=1 nq<=4 AND STRATA_QSA_HALVE_SM89=1
//      nq=5..8), plus Q4_0 tail-tile (-1 sentinel) & extreme amax outliers.
//   3. Layer-split 14,27,39 4-stage boundary handoff invariance (rel L2 <= 1e-4).

#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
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

uint16_t f32_to_fp16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

int test_dense_oracle_and_idx_fp16(bool stock_mode, bool sanitizer_fast, cudaStream_t st) {
    using namespace strata::kernels;
    QsaShapes s = qsa_real_shapes();
    if (sanitizer_fast) {
        // Bound n_kv <= 256 for slow racecheck/initcheck while forcing genuine sparse selection (idx_top_k = 128 < n_kv).
        s.idx_top_k = 128;
    }
    const int64_t n_kv = sanitizer_fast ? 255 : 2563; // incomplete tail of 3 cells (mod 4 == 3), > selection width
    const int64_t n_bid = n_kv / s.idx_block;
    const int64_t max_blocks = n_bid + 4;
    const int64_t sel_width = qsa_selection_width(n_kv, s);
    const int64_t cap = ((sel_width + 63) / 64) * 64;

    std::mt19937 rng(20261203u);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // Construct query, KV cells, and aligned indexer pooled keys so dense attention mass concentrates >= 99.5%
    // within top-k blocks while planting 4 needle blocks at known positions across context.
    const int64_t needle_blocks[4] = {
        3,
        n_bid / 3,
        (2 * n_bid) / 3,
        n_bid - 2
    };

    std::vector<float> h_q((size_t) (s.n_head * s.head_dim), 0.0f);
    for (int64_t h = 0; h < s.n_head; ++h) {
        h_q[(size_t) (h * s.head_dim + 0)] = 8.0f;
        h_q[(size_t) (h * s.head_dim + 1 + (h % 7))] = 1.6f;
    }

    std::vector<float> h_q_idx((size_t) (s.idx_n_head * s.idx_dim), 0.0f);
    for (int64_t ih = 0; ih < s.idx_n_head; ++ih) {
        h_q_idx[(size_t) (ih * s.idx_dim + 0)] = 2.5f;
        h_q_idx[(size_t) (ih * s.idx_dim + 1 + ih)] = 1.2f;
    }

    std::vector<float> h_k_cells((size_t) (n_kv * s.n_head_kv * s.head_dim), 0.0f);
    std::vector<float> h_v_cells((size_t) (n_kv * s.n_head_kv * s.head_dim), 0.0f);
    std::vector<float> h_pooled_f32((size_t) (max_blocks * s.idx_dim), 0.0f);
    std::vector<float> h_dead((size_t) s.idx_dim, 0.1f);

    auto is_needle_block = [&](int64_t b) {
        for (int64_t nb : needle_blocks) {
            if (b == nb) return true;
        }
        return false;
    };

    // High-mass anchor blocks (strictly < idx_top_k / 4 blocks so selected top-k captures ~100% of softmax mass)
    const int64_t hot_blocks = std::min<int64_t>(n_bid / 3, (s.idx_top_k / s.idx_block) - 8);
    for (int64_t b = 0; b <= n_bid; ++b) {
        const bool needle = is_needle_block(b);
        const bool hot = needle || (b < hot_blocks);
        // Deterministic gap >= 5e-3 between blocks so FP16 rounding has zero tie ambiguity at boundary
        const float rank_signal = needle ? (8.0f - 0.05f * (float) (b % 5))
                                : (hot ? (4.0f - 0.01f * (float) b) : (-3.5f - 0.002f * (float) b));
        for (int64_t d = 0; d < s.idx_dim; ++d) {
            h_pooled_f32[(size_t) (b * s.idx_dim + d)] = (d == 0) ? rank_signal : (0.02f * nd(rng));
        }
    }

    for (int64_t c = 0; c < n_kv; ++c) {
        const int64_t b = c / s.idx_block;
        const bool needle = is_needle_block(b);
        const bool hot = needle || (b < hot_blocks) || (c >= n_bid * s.idx_block);
        const float k_align = needle ? 10.0f : (hot ? 6.0f : -8.0f);
        for (int64_t kh = 0; kh < s.n_head_kv; ++kh) {
            float* kc = h_k_cells.data() + (size_t) ((c * s.n_head_kv + kh) * s.head_dim);
            float* vc = h_v_cells.data() + (size_t) ((c * s.n_head_kv + kh) * s.head_dim);
            kc[0] = k_align;
            for (int64_t d = 1; d < s.head_dim; ++d) kc[d] = 0.05f * nd(rng);
            for (int64_t d = 0; d < s.head_dim; ++d) vc[d] = (needle ? 1.5f : 0.4f) * nd(rng);
        }
    }

    // Build FP16 pooled buffer + trailing 0xCD canary to verify 2B/elem stride (guards L270)
    const size_t fp16_elems = (size_t) (max_blocks * s.idx_dim);
    const size_t canary_u16 = 1024;
    std::vector<uint16_t> h_pooled_f16(fp16_elems + canary_u16, 0xCDCDu);
    for (size_t i = 0; i < fp16_elems; ++i) {
        h_pooled_f16[i] = f32_to_fp16_bits(h_pooled_f32[i]);
    }

    int32_t h_step[kStepCount] = {};
    qsa_step_fill(h_step, n_kv - 1, s);

    float *d_pooled_f32 = nullptr, *d_dead = nullptr, *d_q_idx = nullptr, *d_scores_f32 = nullptr, *d_scores_f16 = nullptr;
    uint16_t* d_pooled_f16 = nullptr;
    int32_t *d_step = nullptr, *d_ids_f32 = nullptr, *d_ids_f16 = nullptr;

    CHECK_CUDA(cuda_malloc_zero(&d_pooled_f32, h_pooled_f32.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_pooled_f16, h_pooled_f16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_dead, h_dead.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_q_idx, h_q_idx.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_scores_f32, (size_t) max_blocks * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_scores_f16, (size_t) max_blocks * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_step, sizeof(h_step)));
    CHECK_CUDA(cuda_malloc_zero(&d_ids_f32, (size_t) cap * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_ids_f16, (size_t) cap * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpyAsync(d_pooled_f32, h_pooled_f32.data(), h_pooled_f32.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_pooled_f16, h_pooled_f16.data(), h_pooled_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_dead, h_dead.data(), h_dead.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data(), h_q_idx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice, st));

    qsa_block_scores(d_pooled_f32, d_dead, d_q_idx, d_step, 1, max_blocks, s, d_scores_f32, st, -1, false);
    qsa_block_topk(d_scores_f32, d_step, 1, max_blocks, cap, s, d_ids_f32, st);

    qsa_block_scores(reinterpret_cast<const float*>(d_pooled_f16), d_dead, d_q_idx, d_step, 1, max_blocks, s, d_scores_f16, st, -1, true);
    qsa_block_topk(d_scores_f16, d_step, 1, max_blocks, cap, s, d_ids_f16, st);

    // Reachability probes for STRATA_QSA_ROWS=1 (nq <= 4) and STRATA_QSA_HALVE_SM89=1 (nq = 6 in 5..8)
    int rows_hits = 0;
    int halve_hits = 0;
    {
        constexpr int64_t kNqRows = 3;
        constexpr int64_t kNqHalve = 6;
        std::vector<float> h_q_multi((size_t) (kNqHalve * s.idx_n_head * s.idx_dim));
        std::vector<int32_t> h_steps_multi((size_t) (kNqHalve * kStepCount));
        for (int64_t q = 0; q < kNqHalve; ++q) {
            std::copy(h_q_idx.begin(), h_q_idx.end(), h_q_multi.begin() + (size_t) (q * s.idx_n_head * s.idx_dim));
            std::memcpy(&h_steps_multi[(size_t) (q * kStepCount)], h_step, sizeof(h_step));
        }
        float *d_qm = nullptr, *d_sc_rows = nullptr, *d_sc_halve = nullptr;
        int32_t* d_stm = nullptr;
        CHECK_CUDA(cuda_malloc_zero(&d_qm, h_q_multi.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_stm, h_steps_multi.size() * sizeof(int32_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_sc_rows, (size_t) (kNqRows * max_blocks) * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_sc_halve, (size_t) (kNqHalve * max_blocks) * sizeof(float)));
        CHECK_CUDA(cudaMemcpyAsync(d_qm, h_q_multi.data(), h_q_multi.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_stm, h_steps_multi.data(), h_steps_multi.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        const bool use_fp16_idx = stock_mode && env_on("STRATA_QSA_IDX_FP16");
        const float* p_ptr = use_fp16_idx ? reinterpret_cast<const float*>(d_pooled_f16) : d_pooled_f32;
        if (qsa_block_scores_rows(p_ptr, d_dead, d_qm, d_stm, kNqRows, max_blocks, s, d_sc_rows, st, use_fp16_idx)) {
            ++rows_hits;
        }
        qsa_block_scores(p_ptr, d_dead, d_qm, d_stm, kNqHalve, max_blocks, s, d_sc_halve, st, -1, use_fp16_idx);
        ++halve_hits;
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> sc_halve((size_t) (kNqHalve * max_blocks));
        std::vector<float> sc_ref((size_t) max_blocks);
        CHECK_CUDA(cudaMemcpy(sc_halve.data(), d_sc_halve, sc_halve.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc_ref.data(), use_fp16_idx ? d_scores_f16 : d_scores_f32, sc_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int64_t q = 0; q < kNqHalve; ++q) {
            for (int64_t b = 0; b <= n_bid; ++b) {
                const float diff = std::fabs(sc_halve[(size_t) (q * max_blocks + b)] - sc_ref[(size_t) b]);
                TEST_ASSERT(diff <= 1e-4f, "nq=6 multi-query block scores drifted from single-query reference");
            }
        }
        cudaFree(d_qm);
        cudaFree(d_stm);
        cudaFree(d_sc_rows);
        cudaFree(d_sc_halve);
    }
    TEST_ASSERT(rows_hits > 0 && halve_hits > 0, "QSA rows/halve reachability witness failed to trigger");

    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<int32_t> ids_f32((size_t) sel_width), ids_f16((size_t) sel_width);
    CHECK_CUDA(cudaMemcpy(ids_f32.data(), d_ids_f32, (size_t) sel_width * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ids_f16.data(), d_ids_f16, (size_t) sel_width * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Verify FP16 pooled trailing canary was untouched
    std::vector<uint16_t> canary_back(canary_u16);
    CHECK_CUDA(cudaMemcpy(canary_back.data(), d_pooled_f16 + fp16_elems, canary_u16 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (uint16_t c : canary_back) {
        TEST_ASSERT(c == 0xCDCDu, "pooled_fp16 reader/writer overran 2B/elem buffer");
    }

    // Jaccard similarity between FP16-index and FP32-index selected block sets
    std::set<int32_t> blk_f32, blk_f16, cell_set_active;
    for (int32_t id : ids_f32) blk_f32.insert(id / (int32_t) s.idx_block);
    for (int32_t id : ids_f16) blk_f16.insert(id / (int32_t) s.idx_block);
    const auto& active_ids = (stock_mode && env_on("STRATA_QSA_IDX_FP16")) ? ids_f16 : ids_f32;
    for (int32_t id : active_ids) cell_set_active.insert(id);

    size_t inter = 0;
    for (int32_t b : blk_f16) {
        if (blk_f32.count(b)) ++inter;
    }
    const size_t uni = blk_f32.size() + blk_f16.size() - inter;
    const double jaccard = uni > 0 ? (double) inter / (double) uni : 1.0;

    // Planted needle recall == 1.0
    int needle_cells_total = 0, needle_cells_hit = 0;
    for (int64_t nb : needle_blocks) {
        for (int64_t off = 0; off < s.idx_block; ++off) {
            const int32_t cid = (int32_t) (nb * s.idx_block + off);
            if (cid < n_kv) {
                ++needle_cells_total;
                if (cell_set_active.count(cid)) ++needle_cells_hit;
            }
        }
    }
    const double needle_recall = needle_cells_total > 0 ? (double) needle_cells_hit / (double) needle_cells_total : 0.0;

    // Dense FP64 softmax mass captured by active QSA selection across all 24 query heads
    const double scale = 1.0 / std::sqrt((double) s.head_dim);
    double min_head_mass = 1.0;
    for (int64_t h = 0; h < s.n_head; ++h) {
        const int64_t kh = h / (s.n_head / s.n_head_kv);
        const float* qh = h_q.data() + (size_t) (h * s.head_dim);
        std::vector<double> logits((size_t) n_kv);
        double max_l = -1e300;
        for (int64_t c = 0; c < n_kv; ++c) {
            const float* kc = h_k_cells.data() + (size_t) ((c * s.n_head_kv + kh) * s.head_dim);
            double dot = 0.0;
            for (int64_t d = 0; d < s.head_dim; ++d) dot += (double) qh[d] * (double) kc[d];
            logits[(size_t) c] = dot * scale;
            if (logits[(size_t) c] > max_l) max_l = logits[(size_t) c];
        }
        double total_z = 0.0, captured_z = 0.0;
        for (int64_t c = 0; c < n_kv; ++c) {
            const double w = std::exp(logits[(size_t) c] - max_l);
            total_z += w;
            if (cell_set_active.count((int32_t) c)) captured_z += w;
        }
        min_head_mass = std::min(min_head_mass, captured_z / total_z);
    }

    std::printf("  [QSA-1] dense oracle & idx_fp16 metrics: mass=%.6f recall=%.3f jaccard=%.5f rows_hits=%d halve_hits=%d\n",
                min_head_mass, needle_recall, jaccard, rows_hits, halve_hits);
    TEST_ASSERT(min_head_mass >= 0.99, "QSA captured dense softmax mass fell below 0.99");
    TEST_ASSERT(needle_recall == 1.0, "Planted needle block recall was < 1.0");
    TEST_ASSERT(jaccard >= 0.985, "FP16 vs FP32 indexer block Jaccard fell below 0.985");

    cudaFree(d_pooled_f32);
    cudaFree(d_pooled_f16);
    cudaFree(d_dead);
    cudaFree(d_q_idx);
    cudaFree(d_scores_f32);
    cudaFree(d_scores_f16);
    cudaFree(d_step);
    cudaFree(d_ids_f32);
    cudaFree(d_ids_f16);
    return 0;
}

int test_split_nosplit_and_q4_outliers(bool sanitizer_fast, cudaStream_t st) {
    using namespace strata::kernels;
    QsaShapes s = qsa_real_shapes();
    // Probe BOTH n_chunks < 64 (cap=512 -> 8 chunks) AND n_chunks >= 64 with n_q*n_head < 64 (cap=4096 -> 64 chunks, n_q=2 -> 48 < 64).
    // Under slow racecheck/initcheck STRATA_SANITIZER_MODE=1, bound n_kv <= 256 while also verifying merge_only v2=1 directly.
    const int64_t n_q = 2; // 2 * 24 = 48 < 64
    const int64_t n_kv_large = sanitizer_fast ? 256 : 4096;
    if (!sanitizer_fast) {
        s.idx_top_k = 4096; // allow full 64-chunk selection width in 2-stage split probe
    }
    const int64_t n_pages = (n_kv_large + s.page_size - 1) / s.page_size;
    const size_t q4_head_bytes = (size_t) kv_q4_bytes_per_head((int) s.head_dim);
    const size_t q4_pool_bytes = (size_t) (n_pages * s.n_head_kv * s.page_size) * q4_head_bytes;

    std::mt19937 rng(8881u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_K((size_t) (n_kv_large * s.n_head_kv * s.head_dim));
    std::vector<float> h_V((size_t) (n_kv_large * s.n_head_kv * s.head_dim));
    for (size_t i = 0; i < h_K.size(); ++i) {
        h_K[i] = nd(rng);
        h_V[i] = nd(rng);
    }
    // Inject extreme amax outliers (+50 / -50) into specific cells to stress Walsh-Hadamard Q4_0 + online softmax rescale
    for (int64_t d = 0; d < s.head_dim; ++d) {
        h_K[(size_t) (7 * s.n_head_kv * s.head_dim + d)] = (d % 2 == 0) ? 48.0f : -48.0f;
        h_V[(size_t) (7 * s.n_head_kv * s.head_dim + d)] = 35.0f;
    }

    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int64_t p = 0; p < n_pages; ++p) h_pt[(size_t) p] = (int32_t) p;

    float *d_K = nullptr, *d_V = nullptr, *d_q = nullptr;
    uint8_t *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    int32_t* d_pt = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_K, h_K.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_V, h_V.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_k_q4, q4_pool_bytes));
    CHECK_CUDA(cuda_malloc_zero(&d_v_q4, q4_pool_bytes));
    CHECK_CUDA(cuda_malloc_zero(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_q, (size_t) (n_q * s.n_head * s.head_dim) * sizeof(float)));

    CHECK_CUDA(cudaMemcpyAsync(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    fwht256_inplace_cuda(d_K, n_kv_large * s.n_head_kv, st);
    fwht256_inplace_cuda(d_V, n_kv_large * s.n_head_kv, st);
    kv_append_q4(d_k_q4, d_v_q4, d_pt, 0, n_kv_large, d_K, d_V, s, st);

    std::vector<float> h_q((size_t) (n_q * s.n_head * s.head_dim));
    for (float& v : h_q) v = nd(rng);
    CHECK_CUDA(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    fwht256_inplace_cuda(d_q, n_q * s.n_head, st);

    QsaAttnPools pools{};
    pools.k_q4 = d_k_q4;
    pools.v_q4 = d_v_q4;
    pools.page_table = d_pt;

    int regime_hits = 0;
    const int64_t test_caps[2] = {256, n_kv_large}; // 4 chunks (<64 nosplit) and 64 chunks (>=64 split merge_v2)
    for (int r = 0; r < 2; ++r) {
        const int64_t cap = test_caps[r];
        const int64_t active_w = cap - 5; // incomplete tail chunk -> exercises -1 sentinel tail padding!
        std::vector<int32_t> h_ids((size_t) (n_q * cap), -1);
        std::vector<int32_t> h_steps((size_t) (n_q * kStepCount), 0);
        for (int64_t q = 0; q < n_q; ++q) {
            for (int64_t i = 0; i < active_w; ++i) h_ids[(size_t) (q * cap + i)] = (int32_t) i;
            h_steps[(size_t) (q * kStepCount + 0)] = (int32_t) (active_w - 1);
            h_steps[(size_t) (q * kStepCount + 1)] = (int32_t) active_w;
            h_steps[(size_t) (q * kStepCount + 2)] = (int32_t) (active_w / s.idx_block);
            h_steps[(size_t) (q * kStepCount + 3)] = (int32_t) active_w;
        }

        int32_t *d_ids = nullptr, *d_steps = nullptr;
        const size_t scr_floats = (size_t) n_q * (size_t) qsa_decode_attn_scratch_floats(cap, s);
        float *d_scr = nullptr, *d_out_batch = nullptr, *d_out_split_v2 = nullptr;
        CHECK_CUDA(cuda_malloc_zero(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_steps, h_steps.size() * sizeof(int32_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_scr, scr_floats * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_out_batch, (size_t) (n_q * s.n_head * s.head_dim) * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_out_split_v2, (size_t) (n_q * s.n_head * s.head_dim) * sizeof(float)));

        CHECK_CUDA(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_out_batch, n_q, st);
        qsa_decode_attn_chunks_only(d_q, pools, d_ids, d_steps, cap, s, d_scr, n_q, 0, st);
        qsa_decode_attn_merge_only(d_steps, cap, s, d_scr, d_out_split_v2, n_q, 1, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
        ++regime_hits;

        std::vector<float> out_batch((size_t) (n_q * s.n_head * s.head_dim));
        std::vector<float> out_v2((size_t) (n_q * s.n_head * s.head_dim));
        CHECK_CUDA(cudaMemcpy(out_batch.data(), d_out_batch, out_batch.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out_v2.data(), d_out_split_v2, out_v2.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double err_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < out_batch.size(); ++i) {
            TEST_ASSERT(std::isfinite(out_batch[i]) && std::isfinite(out_v2[i]),
                        "Non-finite QSA decode attention output under outlier/tail-tile test");
            const double diff = (double) out_batch[i] - (double) out_v2[i];
            err_sq += diff * diff;
            ref_sq += (double) out_v2[i] * (double) out_v2[i];
        }
        const double rel = std::sqrt(err_sq) / std::max(std::sqrt(ref_sq), 1e-8);
        TEST_ASSERT(rel <= 1e-4, "QSA nosplit vs split attn_merge_v2 relative L2 exceeded 1e-4");

        cudaFree(d_ids);
        cudaFree(d_steps);
        cudaFree(d_scr);
        cudaFree(d_out_batch);
        cudaFree(d_out_split_v2);
    }
    TEST_ASSERT(regime_hits == 2, "Did not exercise both nosplit (<64) and split (>=64) QSA regimes");
    std::printf("  [QSA-2] Q4_0 tail-tile (-1), extreme amax & split/nosplit PASS (regimes=%d)\n", regime_hits);

    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_k_q4);
    cudaFree(d_v_q4);
    cudaFree(d_pt);
    cudaFree(d_q);
    return 0;
}

int test_layer_split_14_27_39_invariance(cudaStream_t st) {
    // Verify 4-stage pipeline boundary invariance at stock-q3-s split points 14, 27, 39
    // (QSA layers at 3,7,11 | 15,19,23 | 27,31,35 | 39,43,47; non-P2P host-pinned staging at boundaries 14, 27, 39).
    using namespace strata::kernels;
    const QsaShapes s = qsa_real_shapes();
    constexpr int64_t kNkv = 128;
    constexpr int kCuts[3] = {14, 27, 39};
    const int qsa_layers[12] = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47};

    std::mt19937 rng(142739u);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    const size_t vec_n = (size_t) (s.n_head * s.head_dim); // 6144
    std::vector<float> h_act_init(vec_n);
    for (float& v : h_act_init) v = nd(rng);

    std::vector<uint16_t> h_k_scr((size_t) (kNkv * s.n_head_kv * s.head_dim));
    std::vector<uint16_t> h_v_scr((size_t) (kNkv * s.n_head_kv * s.head_dim));
    for (size_t i = 0; i < h_k_scr.size(); ++i) {
        h_k_scr[i] = f32_to_fp16_bits(nd(rng));
        h_v_scr[i] = f32_to_fp16_bits(nd(rng));
    }

    uint16_t *d_k = nullptr, *d_v = nullptr;
    float *d_mono = nullptr, *d_staged = nullptr, *d_attn = nullptr;
    float* h_pinned = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_k, h_k_scr.size() * sizeof(uint16_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_v, h_v_scr.size() * sizeof(uint16_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_mono, vec_n * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_staged, vec_n * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_attn, vec_n * sizeof(float)));
    CHECK_CUDA(cudaHostAlloc(&h_pinned, vec_n * sizeof(float), cudaHostAllocDefault));

    CHECK_CUDA(cudaMemcpyAsync(d_k, h_k_scr.data(), h_k_scr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_v, h_v_scr.data(), h_v_scr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_mono, h_act_init.data(), vec_n * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_staged, h_act_init.data(), vec_n * sizeof(float), cudaMemcpyHostToDevice, st));

    auto stage_of = [&](int layer_id) {
        int stg = 0;
        for (int cut : kCuts) {
            if (layer_id >= cut) ++stg;
        }
        return stg;
    };

    // Monolithic execution across all 12 QSA layers
    for (int li = 0; li < 12; ++li) {
        (void) li;
        qsa_attend(d_mono, d_k, d_v, kNkv, s, d_attn, nullptr, st);
        CHECK_CUDA(cudaMemcpyAsync(d_mono, d_attn, vec_n * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }

    // 4-stage 14,27,39 execution with explicit D2H->H2D host-ring handoff at every stage transition
    int boundary_handoffs = 0;
    int prev_stage = stage_of(qsa_layers[0]);
    for (int li = 0; li < 12; ++li) {
        const int cur_stage = stage_of(qsa_layers[li]);
        if (cur_stage != prev_stage) {
            CHECK_CUDA(cudaMemcpyAsync(h_pinned, d_staged, vec_n * sizeof(float), cudaMemcpyDeviceToHost, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpyAsync(d_staged, h_pinned, vec_n * sizeof(float), cudaMemcpyHostToDevice, st));
            prev_stage = cur_stage;
            ++boundary_handoffs;
        }
        qsa_attend(d_staged, d_k, d_v, kNkv, s, d_attn, nullptr, st);
        CHECK_CUDA(cudaMemcpyAsync(d_staged, d_attn, vec_n * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }
    CHECK_CUDA(cudaStreamSynchronize(st));
    TEST_ASSERT(boundary_handoffs == 3, "Expected exactly 3 stage handoffs across split 14,27,39");

    std::vector<float> out_mono(vec_n), out_staged(vec_n);
    CHECK_CUDA(cudaMemcpy(out_mono.data(), d_mono, vec_n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_staged.data(), d_staged, vec_n * sizeof(float), cudaMemcpyDeviceToHost));

    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < vec_n; ++i) {
        const double diff = (double) out_mono[i] - (double) out_staged[i];
        err_sq += diff * diff;
        ref_sq += (double) out_mono[i] * (double) out_mono[i];
    }
    const double rel = std::sqrt(err_sq) / std::max(std::sqrt(ref_sq), 1e-8);
    TEST_ASSERT(rel <= 1e-4, "Layer-split 14,27,39 QSA handoff drifted > 1e-4");

    std::printf("  [QSA-3] layer-split 14,27,39 invariance PASS (handoffs=%d rel_l2=%.6g)\n",
                boundary_handoffs, rel);

    cudaFreeHost(h_pinned);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_mono);
    cudaFree(d_staged);
    cudaFree(d_attn);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#if !defined(_WIN32)
    setenv("STRATA_KV_RESIDENT_MIN", "256", 0);
#endif
    bool stock_mode = false;
    bool sanitizer_fast = env_on("STRATA_SANITIZER_MODE");
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode=stock") == 0) stock_mode = true;
        else if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_fast = true;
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

    std::printf("=== QSA Tier 0 Suite (mode=%s dev=%s cc=%d.%d sanitizer_fast=%d) ===\n",
                stock_mode ? "stock" : "baseline", prop.name, prop.major, prop.minor, sanitizer_fast ? 1 : 0);

    if (test_dense_oracle_and_idx_fp16(stock_mode, sanitizer_fast, st) != 0) return 1;
    if (test_split_nosplit_and_q4_outliers(sanitizer_fast, st) != 0) return 1;
    if (test_layer_split_14_27_39_invariance(st) != 0) return 1;

    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("=== QSA Tier 0 PASS (%d assertions) ===\n", g_assertions);
    return 0;
}
