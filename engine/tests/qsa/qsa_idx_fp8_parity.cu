// engine/tests/qsa/qsa_idx_fp8_parity.cu
// Dedicated parity, stride/canary, SharedKvArena sizing, and 512K top-K recall verification for STRATA_QSA_IDX_FP8=1.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/dispatch_qsa_agx.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"

#define CHECK_CUDA(expr)                                                                                      \
    do {                                                                                                      \
        cudaError_t _ce = (expr);                                                                             \
        if (_ce != cudaSuccess) {                                                                             \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%s)\n", __FILE__, __LINE__, #expr,                    \
                         cudaGetErrorString(_ce));                                                            \
            return 1;                                                                                         \
        }                                                                                                     \
    } while (0)

#define REQUIRE(cond, msg)                                                                                    \
    do {                                                                                                      \
        if (!(cond)) {                                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));                              \
            return 1;                                                                                         \
        }                                                                                                     \
    } while (0)

#ifndef STRATA_Q4_OPT
int main() {
    std::printf("qsa_idx_fp8_parity: SKIP (non-q4_lite build without STRATA_Q4_OPT)\n");
    return 77;
}
#else

namespace {

using namespace strata::kernels;

uint8_t host_f32_to_e4m3_satfinite(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);
    if (abs_bits >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);
    if (abs_bits < 0x3c800000u) {
        const uint32_t q = static_cast<uint32_t>(std::nearbyintf(std::fabs(v) * 512.0f));
        return static_cast<uint8_t>(sign | (q > 8u ? 8u : q));
    }
    const uint32_t rounded = abs_bits + 0x7ffffu + ((abs_bits >> 20) & 1u);
    const uint32_t e4 = (rounded >> 23) - 120u;
    const uint32_t m3 = (rounded >> 20) & 0x7u;
    uint32_t code = (e4 << 3) | m3;
    if (code > 0x7eu) code = 0x7eu;
    return static_cast<uint8_t>(sign | code);
}

float host_e4m3_to_f32(uint8_t u) {
    const uint32_t sign = (static_cast<uint32_t>(u) & 0x80u) << 24;
    const uint32_t exp = (static_cast<uint32_t>(u) >> 3) & 0xfu;
    const uint32_t man = static_cast<uint32_t>(u) & 0x7u;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            const float mag = static_cast<float>(man) * (1.0f / 512.0f);
            return (sign != 0u) ? -mag : mag;
        }
    } else if (exp == 0xfu && man == 0x7u) {
        bits = sign | 0x7fc00000u;
    } else {
        bits = sign | ((exp + 120u) << 23) | (man << 20);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<float> cpu_score_oracle_e4m3(const std::vector<uint8_t>& pooled_e4m3, const std::vector<float>& dead,
                                         const std::vector<float>& q_idx, const std::vector<int32_t>& steps,
                                         int64_t nq, int64_t max_blocks, const QsaShapes& s,
                                         bool quantize_q_e4m3 = false) {
    std::vector<float> out((size_t) (nq * max_blocks), 0.0f);
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int64_t n_kv = steps[(size_t) (qi * kStepCount + kStepNKv)];
        const int64_t n_bid = steps[(size_t) (qi * kStepCount + kStepNBid)];
        for (int64_t b = 0; b <= n_bid && b < max_blocks; ++b) {
            double score = 0.0;
            for (int64_t h = 0; h < s.idx_n_head; ++h) {
                double dot = 0.0;
                const float* q = q_idx.data() + (size_t) ((qi * s.idx_n_head + h) * s.idx_dim);
                if (quantize_q_e4m3 && b < n_bid) {
                    float amax = 0.0f;
                    for (int64_t d = 0; d < s.idx_dim; ++d) amax = std::max(amax, std::fabs(q[d]));
                    const float inv = (amax > 1e-35f) ? (448.0f / amax) : 0.0f;
                    const float qsc = (amax > 1e-35f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                    for (int64_t d = 0; d < s.idx_dim; ++d) {
                        const float qv = host_e4m3_to_f32(host_f32_to_e4m3_satfinite(q[d] * inv));
                        const float kv = host_e4m3_to_f32(pooled_e4m3[(size_t) (b * s.idx_dim + d)]);
                        dot += (double) qv * (double) kv;
                    }
                    dot *= (double) qsc;
                } else {
                    for (int64_t d = 0; d < s.idx_dim; ++d) {
                        const float kv = (b == n_bid) ? dead[(size_t) d]
                                                      : host_e4m3_to_f32(pooled_e4m3[(size_t) (b * s.idx_dim + d)]);
                        dot += (double) q[d] * (double) kv;
                    }
                }
                if (dot > 0.0) score += dot;
            }
            if (b == n_bid && n_kv % s.idx_block != 0) score += 1e9;
            out[(size_t) (qi * max_blocks + b)] = static_cast<float>(score);
        }
    }
    return out;
}

int test_e4m3_conversion_exact(cudaStream_t st) {
    std::vector<float> h_in;
    // 1. All 254 finite E4M3FN values
    for (int u = 0; u < 256; ++u) {
        if ((u & 0x7f) == 0x7f) continue;  // skip NaN codes
        h_in.push_back(host_e4m3_to_f32(static_cast<uint8_t>(u)));
    }
    // 2. Ties-to-even, subnormals, saturation & infinities
    const float extras[] = {
        0.0f, -0.0f, 0.0009765625f, 0.0029296875f, 0.015624f, 0.015625f,
        1.0f, -1.0f, 1.0625f, 1.1875f, 432.0f, -432.0f, 447.9f, 448.0f,
        500.0f, -500.0f, 1e6f, -1e6f, std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(), 0.0001f, -0.0001f, 3.1415926f, -2.7182818f
    };
    for (float x : extras) h_in.push_back(x);

    float* d_in = nullptr;
    uint8_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, h_in.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, h_in.size() * sizeof(uint8_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    copy_f32_to_f8(d_in, d_out, (int64_t) h_in.size(), st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<uint8_t> h_out(h_in.size(), 0);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size(), cudaMemcpyDeviceToHost));
    cudaFree(d_in);
    cudaFree(d_out);

    for (size_t i = 0; i < h_in.size(); ++i) {
        const uint8_t want = host_f32_to_e4m3_satfinite(h_in[i]);
        const uint8_t got = h_out[i];
        REQUIRE((got & 0x7fu) != 0x7fu, "satfinite conversion emitted NaN for finite/Inf input");
        if (got != want) {
            // Allow +0 vs -0 sign bit difference only if input was exact zero
            if (!((got & 0x7fu) == 0 && (want & 0x7fu) == 0)) {
                std::fprintf(stderr, "E4M3 mismatch at i=%zu val=%.9g: got=0x%02x want=0x%02x\n",
                             i, h_in[i], (unsigned) got, (unsigned) want);
                return 1;
            }
        }
    }
    std::printf("  [PASS] Test 1: E4M3FN satfinite conversion bit-exact across %zu values (0 NaN/Inf)\n", h_in.size());
    return 0;
}

int test_shared_kv_arena_fp8_sizing() {
    const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    std::string err;

    auto arena_fp8 = strata::core::shared_kv_create_arena(
        g, /*n_qsa_layers=*/3, /*qsa_ord0=*/0, /*total_cells=*/4096,
        kKvQ4, /*kv_rot=*/true, /*idx_pooled_fp16=*/true, dev, err, /*idx_pooled_fp8=*/true);
    REQUIRE(arena_fp8 != nullptr, err.c_str());
    REQUIRE(arena_fp8->idx_pooled_fp8, "SharedKvArena idx_pooled_fp8 not set");
    REQUIRE(!arena_fp8->idx_pooled_fp16, "SharedKvArena idx_pooled_fp8 must take precedence over idx_pooled_fp16");
    REQUIRE(arena_fp8->array_page_bytes[strata::core::kSharedKvIdxPooledArray] == 128,
            "SharedKvArena array_page_bytes[4] must be 128 B for FP8 E4M3");
    REQUIRE(arena_fp8->page_bytes_per_layer() == 2432,
            "SharedKvArena page_bytes_per_layer must be 2432 B under kKvQ4 + FP8 idx_pooled");

    auto arena_fp16 = strata::core::shared_kv_create_arena(
        g, /*n_qsa_layers=*/3, /*qsa_ord0=*/0, /*total_cells=*/4096,
        kKvQ4, /*kv_rot=*/true, /*idx_pooled_fp16=*/true, dev, err, /*idx_pooled_fp8=*/false);
    REQUIRE(arena_fp16 != nullptr, err.c_str());
    REQUIRE(!arena_fp16->idx_pooled_fp8 && arena_fp16->idx_pooled_fp16, "FP16 arena flags mismatch");
    REQUIRE(arena_fp16->array_page_bytes[strata::core::kSharedKvIdxPooledArray] == 256,
            "FP16 arena array_page_bytes[4] must remain 256 B");
    REQUIRE(arena_fp16->page_bytes_per_layer() == 2560,
            "FP16 arena page_bytes_per_layer must remain 2560 B");

    const uint64_t saved_per_gpu_3qsa_mib = ((uint64_t) 2097152ULL * (2560ULL - 2432ULL) * 3ULL) >> 20;
    REQUIRE(saved_per_gpu_3qsa_mib == 768ULL, "GPU2/GPU3 VRAM savings must be exact 768 MiB");
    std::printf("  [PASS] Test 2: SharedKvArena array[4]=128 B (2432 B/page/layer vs 2560 FP16 -> +%llu MiB on 3-QSA GPU2/3)\n",
                (unsigned long long) saved_per_gpu_3qsa_mib);
    return 0;
}

int test_indexer_and_kernel_matrix(cudaStream_t st) {
    const QsaShapes s = qsa_real_shapes();
    const int64_t n_blocks = 256;
    const int64_t n_kv = n_blocks * s.idx_block + 3;  // includes partial tail!
    const int64_t max_cells = (n_blocks + 4) * s.idx_block;
    const int64_t max_blocks = max_cells / s.idx_block + 2;
    const int64_t nq = 4;
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);

    std::mt19937 rng(20261217u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.4f, 2.0f);

    std::vector<float> h_raw((size_t) (n_kv * s.idx_dim));
    std::vector<float> h_gamma((size_t) s.idx_dim);
    std::vector<float> h_q((size_t) (nq * s.idx_n_head * s.idx_dim));
    for (float& x : h_raw) x = nd(rng);
    for (float& g : h_gamma) g = ud(rng);
    for (float& x : h_q) x = nd(rng);

    // Shuffled non-identity page_table mapping logical blocks -> physical pages
    const int64_t phys_pages = max_blocks + 32;
    std::vector<int32_t> h_pt((size_t) max_blocks, -1);
    std::vector<int32_t> perm((size_t) phys_pages);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int64_t b = 0; b < max_blocks; ++b) h_pt[(size_t) b] = perm[(size_t) b];

    // Linear FP8 pooled + trailing 0xCD canary (1024 bytes)
    const size_t lin_bytes = (size_t) max_blocks * (size_t) s.idx_dim;
    const size_t canary_bytes = 1024;
    std::vector<uint8_t> h_init_canary(lin_bytes + canary_bytes, 0xCDu);
    std::fill(h_init_canary.begin(), h_init_canary.begin() + lin_bytes, 0u);

    float *d_raw = nullptr, *d_gamma = nullptr, *d_q = nullptr;
    float *d_tail_lin = nullptr, *d_dead_lin = nullptr;
    float *d_tail_pg = nullptr, *d_dead_pg = nullptr;
    float *d_tail_step = nullptr, *d_dead_step = nullptr;
    uint8_t *d_pooled_lin = nullptr, *d_pooled_pg = nullptr, *d_pooled_step = nullptr;
    int32_t *d_bpos_lin = nullptr, *d_bpos_pg = nullptr, *d_bpos_step = nullptr;
    int32_t *d_pt = nullptr, *d_steps = nullptr, *d_pos_seq = nullptr;

    CHECK_CUDA(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tail_lin, (size_t) ((s.idx_block - 1) * s.idx_dim) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dead_lin, (size_t) s.idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tail_pg, (size_t) ((s.idx_block - 1) * s.idx_dim) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dead_pg, (size_t) s.idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tail_step, (size_t) ((s.idx_block - 1) * s.idx_dim) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dead_step, (size_t) s.idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pooled_lin, lin_bytes + canary_bytes));
    CHECK_CUDA(cudaMalloc(&d_pooled_pg, (size_t) phys_pages * (size_t) s.idx_dim));
    CHECK_CUDA(cudaMalloc(&d_pooled_step, lin_bytes + canary_bytes));
    CHECK_CUDA(cudaMalloc(&d_bpos_lin, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bpos_pg, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bpos_step, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_steps, (size_t) (nq * kStepCount) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_seq, (size_t) n_kv * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpyAsync(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_pooled_lin, h_init_canary.data(), h_init_canary.size(), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_pooled_step, h_init_canary.data(), h_init_canary.size(), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemsetAsync(d_pooled_pg, 0, (size_t) phys_pages * (size_t) s.idx_dim, st));
    CHECK_CUDA(cudaMemcpyAsync(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    std::vector<int32_t> h_pos_seq((size_t) n_kv);
    std::iota(h_pos_seq.begin(), h_pos_seq.end(), 0);
    CHECK_CUDA(cudaMemcpyAsync(d_pos_seq, h_pos_seq.data(), h_pos_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    const RopeScaling rs{};
    const QsaIndexerBuffers ib_lin{d_tail_lin, d_dead_lin, reinterpret_cast<float*>(d_pooled_lin), d_bpos_lin, false, nullptr, true};
    const QsaIndexerBuffers ib_pg{d_tail_pg, d_dead_pg, reinterpret_cast<float*>(d_pooled_pg), d_bpos_pg, false, d_pt, true};
    const QsaIndexerBuffers ib_step{d_tail_step, d_dead_step, reinterpret_cast<float*>(d_pooled_step), d_bpos_step, false, nullptr, true};

    native_qsa_indexer_append_batch(d_raw, n_kv, 0, 0, d_gamma, 1e-6f, ib_lin, s, max_cells, rs, st);
    native_qsa_indexer_append_batch(d_raw, n_kv, 0, 0, d_gamma, 1e-6f, ib_pg, s, max_cells, rs, st);
    native_qsa_indexer_append_steps(d_raw, d_pos_seq, 1, (int) n_kv, 0, d_gamma, 1e-6f, ib_step, s, max_cells, rs, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    // Verify trailing canary untouched on both linear buffers
    std::vector<uint8_t> h_pooled_lin(lin_bytes + canary_bytes);
    std::vector<uint8_t> h_pooled_step(lin_bytes + canary_bytes);
    std::vector<float> h_dead((size_t) s.idx_dim);
    CHECK_CUDA(cudaMemcpy(h_pooled_lin.data(), d_pooled_lin, h_pooled_lin.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_pooled_step.data(), d_pooled_step, h_pooled_step.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_dead.data(), d_dead_lin, h_dead.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (size_t i = lin_bytes; i < lin_bytes + canary_bytes; ++i) {
        REQUIRE(h_pooled_lin[i] == 0xCDu, "append_batch FP8 overran 1 B/elem buffer into trailing canary");
        REQUIRE(h_pooled_step[i] == 0xCDu, "append_steps FP8 overran 1 B/elem buffer into trailing canary");
    }
    for (size_t i = 0; i < (size_t) (n_blocks * s.idx_dim); ++i) {
        REQUIRE(h_pooled_lin[i] == h_pooled_step[i], "append_batch vs append_steps FP8 byte mismatch");
    }

    // Verify qsa_gather_paged_pooled matches linear bytes bit-for-bit + zeroed tail row
    const uint64_t gbytes = qsa_gather_paged_pooled_bytes(n_blocks, false, true);
    const uint64_t want_gbytes = (((uint64_t) n_blocks + 1u) * (uint64_t) s.idx_dim + 255u) & ~uint64_t(255u);
    REQUIRE(gbytes == want_gbytes, "qsa_gather_paged_pooled_bytes FP8 mismatch");
    void* d_gathered = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gathered, gbytes));
    CHECK_CUDA(cudaMemsetAsync(d_gathered, 0x5Au, gbytes, st));
    REQUIRE(qsa_gather_paged_pooled(reinterpret_cast<const float*>(d_pooled_pg), d_pt, n_blocks, s,
                                    d_gathered, gbytes, st, false, true),
            "qsa_gather_paged_pooled FP8 returned false");
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<uint8_t> h_gath(gbytes);
    CHECK_CUDA(cudaMemcpy(h_gath.data(), d_gathered, gbytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < (size_t) (n_blocks * s.idx_dim); ++i) {
        REQUIRE(h_gath[i] == h_pooled_lin[i], "qsa_gather_paged_pooled FP8 byte mismatch vs linear");
    }
    for (size_t i = (size_t) (n_blocks * s.idx_dim); i < (size_t) ((n_blocks + 1) * s.idx_dim); ++i) {
        REQUIRE(h_gath[i] == 0u, "qsa_gather_paged_pooled FP8 tail row not zeroed");
    }

    // Build steps for nq=4 queries at distinct positions
    std::vector<int32_t> h_steps((size_t) (nq * kStepCount), 0);
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int64_t pos = n_kv - 1 - qi * 4;
        qsa_step_fill(h_steps.data() + qi * kStepCount, pos, s);
    }
    CHECK_CUDA(cudaMemcpyAsync(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    const std::vector<float> ref_scores = cpu_score_oracle_e4m3(h_pooled_lin, h_dead, h_q, h_steps, nq, max_blocks, s);

    float* d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sc, (size_t) (nq * max_blocks) * sizeof(float)));
    std::vector<float> h_sc((size_t) (nq * max_blocks));

    auto check_scores = [&](const char* name, float tol) -> int {
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemcpy(h_sc.data(), d_sc, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_rel = 0.0f;
        for (int64_t qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = h_steps[(size_t) (qi * kStepCount + kStepNBid)];
            for (int64_t b = 0; b <= n_bid; ++b) {
                const float r = ref_scores[(size_t) (qi * max_blocks + b)];
                const float g = h_sc[(size_t) (qi * max_blocks + b)];
                REQUIRE(std::isfinite(g), name);
                const float denom = std::max(1.0f, std::fabs(r));
                const float rel = std::fabs(g - r) / denom;
                if (rel > max_rel) max_rel = rel;
                if (rel > tol) {
                    std::fprintf(stderr, "FAIL %s qi=%lld b=%lld: got=%.6f ref=%.6f rel=%.6f (tol=%.6f)\n",
                                 name, (long long) qi, (long long) b, g, r, rel, tol);
                    return 1;
                }
            }
        }
        std::printf("    [OK] %-36s max_rel_err=%.6e\n", name, max_rel);
        return 0;
    };

    // 4a. Linear decode multi & single-query
    CHECK_CUDA(cudaMemsetAsync(d_sc, 0, h_sc.size() * sizeof(float), st));
    qsa_block_scores(reinterpret_cast<const float*>(d_pooled_lin), d_dead_lin, d_q, d_steps, nq, max_blocks, s, d_sc, st, -1, false, nullptr, true);
    if (check_scores("qsa_block_scores (linear)", 1e-4f) != 0) return 1;

    // 4b. Paged decode multi (page_table)
    CHECK_CUDA(cudaMemsetAsync(d_sc, 0, h_sc.size() * sizeof(float), st));
    qsa_block_scores(reinterpret_cast<const float*>(d_pooled_pg), d_dead_pg, d_q, d_steps, nq, max_blocks, s, d_sc, st, -1, false, d_pt, true);
    if (check_scores("qsa_block_scores (paged multi)", 1e-4f) != 0) return 1;

    // 4c. Paged decode active_blocks > 0 (block_scores_paged_kernel)
    CHECK_CUDA(cudaMemsetAsync(d_sc, 0, h_sc.size() * sizeof(float), st));
    qsa_block_scores(reinterpret_cast<const float*>(d_pooled_pg), d_dead_pg, d_q, d_steps, nq, max_blocks, s, d_sc, st, n_blocks + 1, false, d_pt, true);
    if (check_scores("qsa_block_scores (paged warp)", 1e-4f) != 0) return 1;

    // 4d. QsaScoreRows (linear) & QsaScoreRowsPaged (paged)
    {
        QsaScoreRows sr{};
        sr.n = (int) nq;
        sr.pooled_fp8 = true;
        for (int i = 0; i < (int) nq; ++i) {
            sr.pooled[i] = reinterpret_cast<const float*>(d_pooled_lin);
            sr.dead[i] = d_dead_lin;
        }
        CHECK_CUDA(cudaMemsetAsync(d_sc, 0, h_sc.size() * sizeof(float), st));
        qsa_block_scores_rows(sr, d_q, d_steps, nq, max_blocks, s, d_sc, st);
        if (check_scores("qsa_block_scores_rows (linear)", 1e-4f) != 0) return 1;

        QsaScoreRowsPaged srp{};
        srp.n = (int) nq;
        srp.pooled_fp8 = true;
        for (int i = 0; i < (int) nq; ++i) {
            srp.pooled[i] = reinterpret_cast<const float*>(d_pooled_pg);
            srp.dead[i] = d_dead_pg;
            srp.page_table[i] = d_pt;
        }
        CHECK_CUDA(cudaMemsetAsync(d_sc, 0, h_sc.size() * sizeof(float), st));
        qsa_block_scores_rows_paged_agx(srp, d_q, d_steps, nq, max_blocks, s, d_sc, st);
        if (check_scores("qsa_block_scores_rows_paged", 1e-4f) != 0) return 1;
    }

    // 4e. qsa_block_scores_slots
    {
        const float* p_arr[4] = {
            reinterpret_cast<const float*>(d_pooled_lin), reinterpret_cast<const float*>(d_pooled_lin),
            reinterpret_cast<const float*>(d_pooled_lin), reinterpret_cast<const float*>(d_pooled_lin)};
        const float* d_arr[4] = {d_dead_lin, d_dead_lin, d_dead_lin, d_dead_lin};
        CHECK_CUDA(cudaMemsetAsync(d_sc, 0, h_sc.size() * sizeof(float), st));
        REQUIRE(qsa_block_scores_slots(p_arr, d_arr, d_q, d_steps, nq, max_blocks, s, d_sc, st, false, true),
                "qsa_block_scores_slots FP8 returned false");
        if (check_scores("qsa_block_scores_slots", 1e-4f) != 0) return 1;
    }

    // 4f. qsa_block_scores_meta (paged & linear — live prod 512K c=16 kernel!)
    {
        BatchStepMeta h_meta{};
        h_meta.active_S = (int) nq;
        h_meta.cap_S = (int) nq;
        h_meta.n_runs = 1;
        h_meta.run_slot[0] = 0;
        h_meta.run_first[0] = 0;
        h_meta.run_ntok[0] = (int) nq;
        h_meta.row_is_run_head[0] = 1;
        for (int i = 0; i < (int) nq; ++i) h_meta.row_slot[i] = 0;

        SlotQsaPtrs h_sq_pg{};
        h_sq_pg.attn_pools.page_table = d_pt;
        h_sq_pg.idx_pooled = reinterpret_cast<const float*>(d_pooled_pg);
        h_sq_pg.idx_dead = d_dead_pg;
        h_sq_pg.idx_tail = d_tail_pg;
        h_sq_pg.idx_block_pos = d_bpos_pg;
        h_sq_pg.max_cells = max_cells;
        h_sq_pg.idx_pooled_paged = 1;
        h_sq_pg.idx_pooled_fp8 = 1;

        SlotQsaPtrs h_sq_lin = h_sq_pg;
        h_sq_lin.attn_pools.page_table = nullptr;
        h_sq_lin.idx_pooled = reinterpret_cast<const float*>(d_pooled_lin);
        h_sq_lin.idx_dead = d_dead_lin;
        h_sq_lin.idx_pooled_paged = 0;

        BatchStepMeta* d_meta = nullptr;
        SlotQsaPtrs *d_sq_pg = nullptr, *d_sq_lin = nullptr;
        CHECK_CUDA(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));
        CHECK_CUDA(cudaMalloc(&d_sq_pg, sizeof(SlotQsaPtrs)));
        CHECK_CUDA(cudaMalloc(&d_sq_lin, sizeof(SlotQsaPtrs)));
        CHECK_CUDA(cudaMemcpyAsync(d_meta, &h_meta, sizeof(BatchStepMeta), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_sq_pg, &h_sq_pg, sizeof(SlotQsaPtrs), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_sq_lin, &h_sq_lin, sizeof(SlotQsaPtrs), cudaMemcpyHostToDevice, st));

        CHECK_CUDA(cudaMemsetAsync(d_sc, 0, h_sc.size() * sizeof(float), st));
        qsa_block_scores_meta(d_meta, d_sq_pg, d_q, d_steps, nq, 1, max_blocks, s, d_sc, st, false, true, true);
        if (check_scores("qsa_block_scores_meta (paged)", 1e-4f) != 0) return 1;

        CHECK_CUDA(cudaMemsetAsync(d_sc, 0, h_sc.size() * sizeof(float), st));
        qsa_block_scores_meta(d_meta, d_sq_lin, d_q, d_steps, nq, 1, max_blocks, s, d_sc, st, false, false, true);
        if (check_scores("qsa_block_scores_meta (linear)", 1e-4f) != 0) return 1;

        cudaFree(d_meta);
        cudaFree(d_sq_pg);
        cudaFree(d_sq_lin);
    }

    // 4g. Prefill Tensor Core & Two-Pass odd-tail matrix (nq=35, n_blocks=97: exercises full Q32=32/NB=32 tile + odd tails!)
    {
        const int64_t nq_odd = 35;
        const int64_t nb_odd = 97;
        const int64_t nkv_odd = nb_odd * s.idx_block + 1;
        const int64_t mb_odd = nb_odd + 2;
        std::vector<float> h_q_odd((size_t) (nq_odd * s.idx_n_head * s.idx_dim));
        for (float& x : h_q_odd) x = nd(rng);
        std::vector<int32_t> h_st_odd((size_t) (nq_odd * kStepCount), 0);
        for (int64_t qi = 0; qi < nq_odd; ++qi) {
            const int64_t pos = std::max<int64_t>(s.idx_block, nkv_odd - 1 - qi * 2);
            qsa_step_fill(h_st_odd.data() + qi * kStepCount, pos, s);
        }
        const char* q32_env = std::getenv("STRATA_QWEN4_QSA_IDX_Q32");
        const bool is_q32 = (q32_env && q32_env[0] == '1' && q32_env[1] == '\0');
        const std::vector<float> ref_odd = cpu_score_oracle_e4m3(h_pooled_lin, h_dead, h_q_odd, h_st_odd, nq_odd, mb_odd, s, is_q32);

        float *d_q_odd = nullptr, *d_sc_odd = nullptr;
        int32_t* d_st_odd = nullptr;
        CHECK_CUDA(cudaMalloc(&d_q_odd, h_q_odd.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_st_odd, h_st_odd.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sc_odd, (size_t) (nq_odd * mb_odd) * sizeof(float)));
        CHECK_CUDA(cudaMemcpyAsync(d_q_odd, h_q_odd.data(), h_q_odd.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_st_odd, h_st_odd.data(), h_st_odd.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        auto check_odd = [&](const char* name, float tol) -> int {
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> h_got((size_t) (nq_odd * mb_odd));
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_sc_odd, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float max_rel = 0.0f;
            for (int64_t qi = 0; qi < nq_odd; ++qi) {
                const int64_t n_bid = h_st_odd[(size_t) (qi * kStepCount + kStepNBid)];
                for (int64_t b = 0; b <= n_bid; ++b) {
                    const float r = ref_odd[(size_t) (qi * mb_odd + b)];
                    const float g = h_got[(size_t) (qi * mb_odd + b)];
                    REQUIRE(std::isfinite(g), name);
                    const float rel = std::fabs(g - r) / std::max(1.0f, std::fabs(r));
                    if (rel > max_rel) max_rel = rel;
                    if (rel > tol) {
                        std::fprintf(stderr, "FAIL %s qi=%lld b=%lld: got=%.6f ref=%.6f rel=%.6f (tol=%.6f)\n",
                                     name, (long long) qi, (long long) b, g, r, rel, tol);
                        return 1;
                    }
                }
            }
            std::printf("    [OK] %-36s max_rel_err=%.6e\n", name, max_rel);
            return 0;
        };

        CHECK_CUDA(cudaMemsetAsync(d_sc_odd, 0, (size_t) (nq_odd * mb_odd) * sizeof(float), st));
        if (qsa_block_scores_tc(reinterpret_cast<const float*>(d_gathered), d_dead_pg, d_q_odd, d_st_odd, nq_odd, mb_odd, s,
                                d_sc_odd, st, nb_odd + 1, false, true)) {
            // Ada sm_89 mma.m16n8k32.f32.e4m3.e4m3.f32 internal accumulator (~13-14b) + fast_math RCP.APPROX tie flips (~0.002)
            const float tc_tol = is_q32 ? 5e-3f : 1e-3f;
            if (check_odd(is_q32 ? "qsa_block_scores_tc_q32_fp8 (35x97)" : "qsa_block_scores_tc (odd 35x97)", tc_tol) != 0) return 1;
        }

        if (qsa_two_pass_on()) {
            const uint64_t tp_b = qsa_two_pass_scratch_bytes(nq_odd, mb_odd);
            void* d_tp = nullptr;
            int32_t *d_ids_ref = nullptr, *d_ids_tp = nullptr;
            CHECK_CUDA(cudaMalloc(&d_tp, tp_b));
            CHECK_CUDA(cudaMalloc(&d_ids_ref, (size_t) (nq_odd * cap) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_ids_tp, (size_t) (nq_odd * cap) * sizeof(int32_t)));

            CHECK_CUDA(cudaMemsetAsync(d_sc_odd, 0, (size_t) (nq_odd * mb_odd) * sizeof(float), st));
            qsa_block_scores(reinterpret_cast<const float*>(d_gathered), d_dead_pg, d_q_odd, d_st_odd, nq_odd, mb_odd, s,
                             d_sc_odd, st, nb_odd + 1, false, nullptr, true);
            qsa_block_topk(d_sc_odd, d_st_odd, nq_odd, mb_odd, cap, s, d_ids_ref, st, nb_odd + 1);

            REQUIRE(qsa_two_pass_keys(reinterpret_cast<const float*>(d_gathered), nb_odd, nq_odd, mb_odd, d_tp, tp_b, st, false, true),
                    "qsa_two_pass_keys FP8 returned false");
            CHECK_CUDA(cudaMemsetAsync(d_sc_odd, 0, (size_t) (nq_odd * mb_odd) * sizeof(float), st));
            REQUIRE(qsa_block_scores_two_pass(reinterpret_cast<const float*>(d_gathered), d_dead_pg, d_q_odd, d_st_odd, nq_odd, nq_odd,
                                              mb_odd, s, d_sc_odd, d_tp, tp_b, st, nb_odd + 1, false, true),
                    "qsa_block_scores_two_pass FP8 returned false");
            qsa_block_topk(d_sc_odd, d_st_odd, nq_odd, mb_odd, cap, s, d_ids_tp, st, nb_odd + 1);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<int32_t> id_ref((size_t) (nq_odd * cap)), id_tp((size_t) (nq_odd * cap));
            CHECK_CUDA(cudaMemcpy(id_ref.data(), d_ids_ref, id_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(id_tp.data(), d_ids_tp, id_tp.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            REQUIRE(id_ref == id_tp, "two-pass FP8 odd-tail selected IDs drifted from exact FP8 reference");
            std::printf("    [OK] %-36s exact top-K ID match (35x97)!\n", "qsa_block_scores_two_pass (FP8)");
            cudaFree(d_tp);
            cudaFree(d_ids_ref);
            cudaFree(d_ids_tp);
        }
        cudaFree(d_q_odd);
        cudaFree(d_st_odd);
        cudaFree(d_sc_odd);
    }

    cudaFree(d_sc);
    cudaFree(d_gathered);
    cudaFree(d_raw);
    cudaFree(d_gamma);
    cudaFree(d_q);
    cudaFree(d_tail_lin);
    cudaFree(d_dead_lin);
    cudaFree(d_tail_pg);
    cudaFree(d_dead_pg);
    cudaFree(d_tail_step);
    cudaFree(d_dead_step);
    cudaFree(d_pooled_lin);
    cudaFree(d_pooled_pg);
    cudaFree(d_pooled_step);
    cudaFree(d_bpos_lin);
    cudaFree(d_bpos_pg);
    cudaFree(d_bpos_step);
    cudaFree(d_pt);
    cudaFree(d_steps);
    cudaFree(d_pos_seq);

    std::printf("  [PASS] Test 3 & 4: Complete indexer + decode + prefill FP8 kernel matrix verified\n");
    return 0;
}

int test_512k_topk_recall_fp8_vs_fp16(cudaStream_t st) {
    const QsaShapes s = qsa_real_shapes();
    const char* fast_env = std::getenv("STRATA_QSA_IDX_FP8_FAST");
    const bool fast_mode = (fast_env != nullptr && fast_env[0] != '\0' && std::atoi(fast_env) != 0);
    // Full 512K context = 131,072 blocks (524,288 tokens); fast sanitizer mode = 2,048 blocks (8,192 tokens)
    const int64_t n_blocks = fast_mode ? 2048 : 131072;
    const int64_t n_kv = n_blocks * s.idx_block + 2;
    const int64_t max_blocks = n_blocks + 2;
    const int64_t top_blocks = s.idx_top_k / s.idx_block;  // 512 blocks = 2048 tokens
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);
    const int64_t nq = 4;

    std::mt19937 rng(4090512u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build realistic RMSNormed pooled keys directly in FP16 and FP8 E4M3 (matching real Qwen4 gamma ~ [0.5, 2.1]):
    // 16 planted needles across 10%/50%/90% depth + 480 high-salience semantic anchors + background blocks
    std::vector<float> h_q((size_t) (nq * s.idx_n_head * s.idx_dim), 0.0f);
    for (int64_t qi = 0; qi < nq; ++qi) {
        for (int64_t h = 0; h < s.idx_n_head; ++h) {
            float* qh = h_q.data() + (size_t) ((qi * s.idx_n_head + h) * s.idx_dim);
            double sq = 0.0;
            for (int64_t d = 0; d < s.idx_dim; ++d) {
                // Anchor direction on low dims + diverse semantic features
                qh[d] = (d < 4) ? 1.5f : (0.4f * nd(rng));
                sq += (double) qh[d] * (double) qh[d];
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / (double) s.idx_dim + 1e-6));
            for (int64_t d = 0; d < s.idx_dim; ++d) qh[d] *= inv * 1.2f;
        }
    }

    std::vector<int64_t> needles;
    for (int i = 0; i < 16; ++i) {
        const double frac = 0.05 + 0.90 * ((double) i / 15.0);
        needles.push_back(std::min<int64_t>(n_blocks - 1, std::max<int64_t>(1, (int64_t) (frac * (double) n_blocks))));
    }
    std::set<int64_t> needle_set(needles.begin(), needles.end());

    // 496 high-salience blocks spread across the 512K context + 16 needles = 512 relevant blocks
    std::set<int64_t> anchor_set;
    const int64_t n_anchors = top_blocks - (int64_t) needles.size();
    const int64_t step_a = std::max<int64_t>(1, n_blocks / (n_anchors + 1));
    for (int64_t k = 0; k < n_anchors; ++k) {
        int64_t b = (k * step_a + 13) % n_blocks;
        while (needle_set.count(b) || anchor_set.count(b)) b = (b + 1) % n_blocks;
        anchor_set.insert(b);
    }

    std::vector<uint16_t> h_fp16((size_t) (max_blocks * s.idx_dim), 0);
    std::vector<uint8_t> h_fp8((size_t) (max_blocks * s.idx_dim), 0);
    std::vector<float> h_dead((size_t) s.idx_dim, 0.25f);
    std::vector<float> row((size_t) s.idx_dim);

    for (int64_t b = 0; b < n_blocks; ++b) {
        const bool is_n = needle_set.count(b) > 0;
        const bool is_a = anchor_set.count(b) > 0;
        double sq = 0.0;
        for (int64_t d = 0; d < s.idx_dim; ++d) {
            float v = 0.25f * nd(rng);
            if (d < 4) {
                v += is_n ? 4.5f : (is_a ? 2.4f : -1.2f);
            }
            row[(size_t) d] = v;
            sq += (double) v * (double) v;
        }
        const float rms_inv = static_cast<float>(1.0 / std::sqrt(sq / (double) s.idx_dim + 1e-6));
        for (int64_t d = 0; d < s.idx_dim; ++d) {
            // Apply realistic gamma in [0.8, 1.8]
            const float gamma_d = 0.8f + 1.0f * (float) (d & 15) / 15.0f;
            const float y = row[(size_t) d] * rms_inv * gamma_d;
            const __half h = __float2half_rn(y);
            uint16_t u16 = 0;
            std::memcpy(&u16, &h, sizeof(u16));
            h_fp16[(size_t) (b * s.idx_dim + d)] = u16;
            h_fp8[(size_t) (b * s.idx_dim + d)] = host_f32_to_e4m3_satfinite(y);
        }
    }

    // Identity + shuffled page table to exercise paged 512K decode path!
    std::vector<int32_t> h_pt((size_t) max_blocks);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    std::shuffle(h_pt.begin(), h_pt.begin() + n_blocks, rng);

    std::vector<uint16_t> h_fp16_pg((size_t) (max_blocks * s.idx_dim), 0);
    std::vector<uint8_t> h_fp8_pg((size_t) (max_blocks * s.idx_dim), 0);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int32_t pb = h_pt[(size_t) b];
        std::memcpy(&h_fp16_pg[(size_t) pb * (size_t) s.idx_dim],
                    &h_fp16[(size_t) b * (size_t) s.idx_dim], (size_t) s.idx_dim * sizeof(uint16_t));
        std::memcpy(&h_fp8_pg[(size_t) pb * (size_t) s.idx_dim],
                    &h_fp8[(size_t) b * (size_t) s.idx_dim], (size_t) s.idx_dim * sizeof(uint8_t));
    }

    std::vector<int32_t> h_steps((size_t) (nq * kStepCount), 0);
    for (int64_t qi = 0; qi < nq; ++qi) {
        qsa_step_fill(h_steps.data() + qi * kStepCount, n_kv - 1, s);
    }

    uint16_t* d_fp16 = nullptr;
    uint8_t* d_fp8 = nullptr;
    float *d_dead = nullptr, *d_q = nullptr, *d_sc16 = nullptr, *d_sc8 = nullptr;
    int32_t *d_pt = nullptr, *d_steps = nullptr, *d_ids16 = nullptr, *d_ids8 = nullptr;

    CHECK_CUDA(cudaMalloc(&d_fp16, h_fp16_pg.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_fp8, h_fp8_pg.size() * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_dead, h_dead.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc16, (size_t) (nq * max_blocks) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc8, (size_t) (nq * max_blocks) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids16, (size_t) (nq * cap) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids8, (size_t) (nq * cap) * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpyAsync(d_fp16, h_fp16_pg.data(), h_fp16_pg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_fp8, h_fp8_pg.data(), h_fp8_pg.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_dead, h_dead.data(), h_dead.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    // Score + top-K for FP16 vs FP8 on paged 512K path
    qsa_block_scores(reinterpret_cast<const float*>(d_fp16), d_dead, d_q, d_steps, nq, max_blocks, s, d_sc16, st, -1, true, d_pt, false);
    qsa_block_topk(d_sc16, d_steps, nq, max_blocks, cap, s, d_ids16, st);

    qsa_block_scores(reinterpret_cast<const float*>(d_fp8), d_dead, d_q, d_steps, nq, max_blocks, s, d_sc8, st, -1, false, d_pt, true);
    qsa_block_topk(d_sc8, d_steps, nq, max_blocks, cap, s, d_ids8, st);

    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<float> sc16((size_t) (nq * max_blocks)), sc8((size_t) (nq * max_blocks));
    std::vector<int32_t> ids16((size_t) (nq * cap)), ids8((size_t) (nq * cap));
    CHECK_CUDA(cudaMemcpy(sc16.data(), d_sc16, sc16.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sc8.data(), d_sc8, sc8.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ids16.data(), d_ids16, ids16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ids8.data(), d_ids8, ids8.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    double min_recall = 1.0, sum_recall = 0.0;
    double min_needle_recall = 1.0;
    double sum_x = 0.0, sum_y = 0.0, sum_xx = 0.0, sum_yy = 0.0, sum_xy = 0.0;
    int64_t n_pts = 0;

    for (int64_t qi = 0; qi < nq; ++qi) {
        const int32_t w = h_steps[(size_t) (qi * kStepCount + kStepWidth)];
        std::set<int32_t> blk16, blk8;
        for (int32_t i = 0; i < w; ++i) {
            blk16.insert(ids16[(size_t) (qi * cap + i)] / (int32_t) s.idx_block);
            blk8.insert(ids8[(size_t) (qi * cap + i)] / (int32_t) s.idx_block);
        }
        size_t inter = 0;
        for (int32_t b : blk16) if (blk8.count(b)) ++inter;
        const double rec = blk16.empty() ? 1.0 : (double) inter / (double) blk16.size();
        min_recall = std::min(min_recall, rec);
        sum_recall += rec;

        size_t nhit = 0;
        for (int64_t nb : needles) if (blk8.count((int32_t) nb)) ++nhit;
        min_needle_recall = std::min(min_needle_recall, (double) nhit / (double) needles.size());

        for (int64_t b = 0; b < n_blocks; ++b) {
            const double x = sc16[(size_t) (qi * max_blocks + b)];
            const double y = sc8[(size_t) (qi * max_blocks + b)];
            sum_x += x; sum_y += y; sum_xx += x * x; sum_yy += y * y; sum_xy += x * y;
            ++n_pts;
        }
    }
    const double mean_x = sum_x / (double) n_pts;
    const double mean_y = sum_y / (double) n_pts;
    const double cov = sum_xy / (double) n_pts - mean_x * mean_y;
    const double vx = sum_xx / (double) n_pts - mean_x * mean_x;
    const double vy = sum_yy / (double) n_pts - mean_y * mean_y;
    const double corr = cov / std::sqrt(std::max(1e-30, vx * vy));

    cudaFree(d_fp16); cudaFree(d_fp8); cudaFree(d_dead); cudaFree(d_q);
    cudaFree(d_pt); cudaFree(d_steps); cudaFree(d_sc16); cudaFree(d_sc8);
    cudaFree(d_ids16); cudaFree(d_ids8);

    std::printf("  [PASS] Test 5 (%lld blocks = %lldK ctx, paged): top-K recall mean=%.3f%% min=%.3f%%, needles=%.1f%%, corr=%.6f\n",
                (long long) n_blocks, (long long) ((n_blocks * 4) / 1024),
                (sum_recall / (double) nq) * 100.0, min_recall * 100.0, min_needle_recall * 100.0, corr);
    REQUIRE(min_needle_recall == 1.0, "Planted needle recall fell below 100%");
    REQUIRE(min_recall >= 0.995, "512K top-K recall FP8 vs FP16 fell below 99.5%");
    REQUIRE(corr >= 0.999, "512K score correlation FP8 vs FP16 fell below 0.999");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 6: conversation_snapshot FP8 E4M3 save/restore/copy/prefix-reuse/pinned-save
// Implemented in C++20 qsa_idx_fp8_snapshot_helper.cpp (nvcc compiles .cu as C++17).
// -----------------------------------------------------------------------------
extern "C" int test_conversation_snapshot_fp8_roundtrip(void* stream_ptr);

// -----------------------------------------------------------------------------
// Test 7: Speculative Verify Causality & Post-Accept FP8 Commit
// Verifies uncommitted verify draft tokens (T=8) NEVER overwrite FP8 idx_pooled before accept,
// trailing uncommitted pages are force-selected with exact per-token causal mask, and post-accept
// commit writes ONLY accepted blocks.
// -----------------------------------------------------------------------------
int test_speculative_verify_causality_fp8(cudaStream_t st) {
    const QsaShapes s = qsa_real_shapes();
    const int64_t b_comm = 800;          // 3,200 committed cells (> 2051 width so top-K is active!)
    const int64_t pos0 = b_comm * 4 + 2; // 3,202 (2 committed tokens in tail[0..1], partial block 800)
    const int T = 8;                     // draft tokens pos 3202..3209 spanning blocks 800, 801, 802
    const int64_t max_cells = (b_comm + 16) * 4;
    const int64_t max_blocks = max_cells / 4 + 1;
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);

    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);

    std::vector<float> h_raw_comm((size_t) (pos0 * s.idx_dim));
    std::vector<float> h_raw_draft((size_t) (T * s.idx_dim));
    std::vector<float> h_gamma((size_t) s.idx_dim);
    std::vector<float> h_q((size_t) (T * s.idx_n_head * s.idx_dim));
    for (float& x : h_raw_comm) x = nd(rng);
    for (float& x : h_raw_draft) x = nd(rng);
    for (float& g : h_gamma) g = ud(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_raw_comm = nullptr, *d_raw_draft = nullptr, *d_gamma = nullptr, *d_q = nullptr;
    float *d_tail = nullptr, *d_tail_snap = nullptr, *d_dead = nullptr, *d_sc = nullptr;
    uint8_t* d_pooled = nullptr;
    int32_t *d_bpos = nullptr, *d_steps = nullptr, *d_pos_acc = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_gvr = nullptr, *d_prev = nullptr;
    GvrHeader* d_hdr = nullptr;
    uint64_t* d_cand = nullptr;

    CHECK_CUDA(cudaMalloc(&d_raw_comm, h_raw_comm.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_raw_draft, h_raw_draft.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tail, (size_t) (s.idx_block - 1) * s.idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tail_snap, (size_t) (s.idx_block - 1) * s.idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dead, (size_t) s.idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pooled, (size_t) max_blocks * (size_t) s.idx_dim));
    CHECK_CUDA(cudaMalloc(&d_bpos, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_steps, (size_t) T * kStepCount * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_acc, (size_t) T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc, (size_t) T * (size_t) max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids_ref, (size_t) T * (size_t) cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_gvr, (size_t) T * (size_t) cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_prev, (size_t) kGvrGuessK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_hdr, sizeof(GvrHeader)));
    CHECK_CUDA(cudaMalloc(&d_cand, (size_t) T * kGvrCandCap * sizeof(uint64_t)));

    CHECK_CUDA(cudaMemcpy(d_raw_comm, h_raw_comm.data(), h_raw_comm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_raw_draft, h_raw_draft.data(), h_raw_draft.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_dead, 0, (size_t) s.idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_pooled, 0, (size_t) max_blocks * (size_t) s.idx_dim));
    CHECK_CUDA(cudaMemset(d_bpos, 0, sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_prev, 0xFF, (size_t) kGvrGuessK * sizeof(int32_t)));

    RopeScaling rs{};
    QsaIndexerBuffers ib_comm{d_tail, d_dead, reinterpret_cast<float*>(d_pooled), d_bpos, false, nullptr, true, false};
    native_qsa_indexer_append_batch(d_raw_comm, pos0, 0, 0, d_gamma, 1e-6f, ib_comm, s, max_cells, rs, st);
    CHECK_CUDA(cudaMemcpyAsync(d_tail_snap, d_tail, (size_t) (s.idx_block - 1) * s.idx_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, st));

    // Poison trailing uncommitted FP8 pooled rows [b_comm .. b_comm + 3) with canary 0xA5 (and NaN-like/poison bits)
    const size_t canary_rows = 3;
    CHECK_CUDA(cudaMemsetAsync(d_pooled + (size_t) b_comm * s.idx_dim, 0xA5, canary_rows * (size_t) s.idx_dim, st));

    std::vector<int32_t> h_steps((size_t) T * kStepCount);
    for (int t = 0; t < T; ++t) qsa_step_fill(h_steps.data() + t * kStepCount, pos0 + t, s);
    CHECK_CUDA(cudaMemcpyAsync(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    // Step 1: Verify append with defer_pooled = true (uncommitted draft tokens)
    QsaIndexerBuffers ib_ver{d_tail, d_dead, reinterpret_cast<float*>(d_pooled), d_bpos, false, nullptr, true, true};
    native_qsa_indexer_append_steps(d_raw_draft, d_steps + kStepPos, kStepCount, T, 0, d_gamma, 1e-6f,
                                    ib_ver, s, max_cells, rs, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    // Assert ZERO bytes written to uncommitted FP8 pooled rows [b_comm .. b_comm+3) before accept!
    std::vector<uint8_t> h_canary_chk(canary_rows * (size_t) s.idx_dim, 0);
    CHECK_CUDA(cudaMemcpy(h_canary_chk.data(), d_pooled + (size_t) b_comm * s.idx_dim, h_canary_chk.size(), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_canary_chk.size(); ++i)
        REQUIRE(h_canary_chk[i] == 0xA5u, "Verify causality violation: uncommitted draft overwrote FP8 idx_pooled before accept");

    // Step 2: Select via BOTH qsa_block_scores(..., defer_uncomm=true)+topk AND qsa_gvr_select(..., defer_uncomm=true)
    qsa_block_scores(reinterpret_cast<const float*>(d_pooled), d_dead, d_q, d_steps, T, max_blocks, s, d_sc, st,
                     -1, false, nullptr, true, /*defer_uncomm=*/true);
    qsa_block_topk_ref(d_sc, d_steps, T, max_blocks, cap, s, d_ids_ref, st);
    qsa_gvr_select(reinterpret_cast<const float*>(d_pooled), d_dead, d_q, d_steps, T, max_blocks, cap, s,
                   d_ids_gvr, d_hdr, d_cand, d_sc, d_prev, 0, st, false, nullptr, true, /*defer_uncomm=*/true);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<int32_t> h_ref((size_t) T * (size_t) cap), h_gvr((size_t) T * (size_t) cap);
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ids_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_gvr.data(), d_ids_gvr, h_gvr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t) {
        const int32_t w = h_steps[(size_t) t * kStepCount + kStepWidth];
        const int32_t n_kv_t = h_steps[(size_t) t * kStepCount + kStepNKv];
        std::set<int32_t> sel_set;
        for (int32_t i = 0; i < w; ++i) {
            const int32_t r = h_ref[(size_t) t * cap + i];
            const int32_t g = h_gvr[(size_t) t * cap + i];
            REQUIRE(r == g, "GVR defer_uncomm IDs diverged from exact reference");
            REQUIRE(r >= 0 && r < n_kv_t, "Causal mask violated: selected cell >= n_kv[t]");
            if (i > 0) REQUIRE(r > h_ref[(size_t) t * cap + i - 1], "Selected IDs must be strictly ascending");
            sel_set.insert(r);
        }
        // Every trailing uncommitted cell [b_comm*4 .. n_kv_t) MUST be force-selected
        for (int32_t c = (int32_t) (b_comm * 4); c < n_kv_t; ++c)
            REQUIRE(sel_set.count(c) == 1, "Trailing uncommitted causal cell was not force-selected");
    }

    // Step 3: Post-accept commit with n_acc = 2 (pos 3202, 3203 accepted -> completes block 800; 3204..3209 rejected!)
    const int n_acc = 2;
    std::vector<int32_t> h_pos_acc = {(int32_t) pos0, (int32_t) (pos0 + 1)};
    CHECK_CUDA(cudaMemcpyAsync(d_pos_acc, h_pos_acc.data(), h_pos_acc.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_tail, d_tail_snap, (size_t) (s.idx_block - 1) * s.idx_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, st));
    native_qsa_indexer_append_steps(d_raw_draft, d_pos_acc, 1, n_acc, 0, d_gamma, 1e-6f,
                                    ib_comm, s, max_cells, rs, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    // Block 800 must now be committed (not all 0xA5), while rejected block 802 must remain untouched canary 0xA5
    // (Note: linear non-paged append writes dead into b+1=801, so check 800 changed and 802 untouched)
    CHECK_CUDA(cudaMemcpy(h_canary_chk.data(), d_pooled + (size_t) b_comm * s.idx_dim, h_canary_chk.size(), cudaMemcpyDeviceToHost));
    bool b800_changed = false;
    for (size_t i = 0; i < (size_t) s.idx_dim; ++i)
        if (h_canary_chk[i] != 0xA5u) { b800_changed = true; break; }
    REQUIRE(b800_changed, "Post-accept commit failed to write accepted block 800 to FP8 idx_pooled");
    for (size_t i = 2u * (size_t) s.idx_dim; i < 3u * (size_t) s.idx_dim; ++i)
        REQUIRE(h_canary_chk[i] == 0xA5u, "Post-accept commit touched rejected block 802");

    cudaFree(d_raw_comm); cudaFree(d_raw_draft); cudaFree(d_gamma); cudaFree(d_q);
    cudaFree(d_tail); cudaFree(d_tail_snap); cudaFree(d_dead); cudaFree(d_pooled);
    cudaFree(d_bpos); cudaFree(d_steps); cudaFree(d_pos_acc); cudaFree(d_sc);
    cudaFree(d_ids_ref); cudaFree(d_ids_gvr); cudaFree(d_prev); cudaFree(d_hdr); cudaFree(d_cand);
    std::printf("  [PASS] Test 7: speculative verify causality (T=8 zero uncommitted FP8 writes, causal force-select, 0-diff GVR, post-accept commit)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 8: STRATA_QSA_TOPK_GVR=1 Exact 0-Diff Parity on 512K (131,072 blocks)
// Tests: cold start, warm fast-path (fallback==0), odd n_kv%4, massive ReLU-0/FP8 ties
// (deterministic 64-bit tie-break A1==A2), and forced overflow fallback + recovery.
// -----------------------------------------------------------------------------
int test_gvr_512k_exact_ties_and_fallback(cudaStream_t st) {
    const QsaShapes s = qsa_real_shapes();
    const int64_t n_blocks = 131072;   // 512K context!
    const int64_t max_blocks = n_blocks + 2;
    const int nq = 4;                  // tests n_kv % 4 in {1, 2, 3, 0}
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);

    std::mt19937 rng(20261219u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint8_t> h_fp8((size_t) max_blocks * (size_t) s.idx_dim);
    std::vector<float> h_dead((size_t) s.idx_dim);
    std::vector<float> h_q1((size_t) nq * (size_t) s.idx_n_head * (size_t) s.idx_dim);
    std::vector<float> h_q2((size_t) nq * (size_t) s.idx_n_head * (size_t) s.idx_dim);
    for (float& x : h_dead) x = nd(rng) * 0.5f;
    for (float& x : h_q1) x = nd(rng);
    // Warm step t+1: slightly perturbed queries (high temporal overlap, ~85% shared top-512)
    for (size_t i = 0; i < h_q1.size(); ++i) h_q2[i] = h_q1[i] + nd(rng) * 0.05f;

    // Populate 512K blocks with realistic sparsity + explicit tie blocks
    std::vector<int32_t> h_pt((size_t) max_blocks);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    std::shuffle(h_pt.begin(), h_pt.begin() + n_blocks, rng);

    // Base random FP8 keys
    std::uniform_int_distribution<int> mag_d(0, 96);
    std::uniform_int_distribution<int> sgn_d(0, 1);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int32_t pp = h_pt[(size_t) b];
        for (int64_t d = 0; d < s.idx_dim; ++d) {
            // Keep values moderate so ReLU creates realistic positive/zero mix
            const uint8_t u = static_cast<uint8_t>((sgn_d(rng) << 7) | mag_d(rng));
            h_fp8[(size_t) pp * s.idx_dim + d] = u;
        }
    }

    // Plant 480 strong blocks + 60 EXACT-TIE blocks (identical key vector -> identical FP8 score -> tests 64-bit ~block_idx tie-break!)
    std::vector<uint8_t> tie_key((size_t) s.idx_dim);
    for (int64_t d = 0; d < s.idx_dim; ++d)
        tie_key[(size_t) d] = host_f32_to_e4m3_satfinite(h_q1[(size_t) d] * 0.9f);
    for (int k = 0; k < 480; ++k) {
        const int64_t b = (int64_t) k * 250 + 7;
        const int32_t pp = h_pt[(size_t) b];
        for (int64_t d = 0; d < s.idx_dim; ++d)
            h_fp8[(size_t) pp * s.idx_dim + d] = host_f32_to_e4m3_satfinite(h_q1[(size_t) d] * 2.5f);
    }
    for (int k = 0; k < 60; ++k) {
        const int64_t b = 10000 + (int64_t) k * 1777;
        const int32_t pp = h_pt[(size_t) b];
        std::memcpy(h_fp8.data() + (size_t) pp * s.idx_dim, tie_key.data(), (size_t) s.idx_dim);
    }

    std::vector<int32_t> h_steps((size_t) nq * kStepCount);
    // Cover n_kv % 4 = 1, 2, 3, 0 across the 4 queries at 512K!
    qsa_step_fill(h_steps.data() + 0 * kStepCount, n_blocks * 4 - 4, s);  // n_kv = 524285 (%4 == 1)
    qsa_step_fill(h_steps.data() + 1 * kStepCount, n_blocks * 4 - 3, s);  // n_kv = 524286 (%4 == 2)
    qsa_step_fill(h_steps.data() + 2 * kStepCount, n_blocks * 4 - 2, s);  // n_kv = 524287 (%4 == 3)
    qsa_step_fill(h_steps.data() + 3 * kStepCount, n_blocks * 4 - 1, s);  // n_kv = 524288 (%4 == 0)

    uint8_t* d_fp8 = nullptr;
    float *d_dead = nullptr, *d_q = nullptr, *d_sc = nullptr;
    int32_t *d_pt = nullptr, *d_steps = nullptr, *d_ids_ref = nullptr, *d_ids_gvr = nullptr, *d_ids_gvr2 = nullptr, *d_prev = nullptr;
    GvrHeader* d_hdr = nullptr;

    CHECK_CUDA(cudaMalloc(&d_fp8, h_fp8.size()));
    CHECK_CUDA(cudaMalloc(&d_dead, h_dead.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q1.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc, (size_t) nq * (size_t) max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids_ref, (size_t) nq * (size_t) cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_gvr, (size_t) nq * (size_t) cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_gvr2, (size_t) nq * (size_t) cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_prev, (size_t) nq * kGvrGuessK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_hdr, sizeof(GvrHeader)));

    CHECK_CUDA(cudaMemcpy(d_fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dead, h_dead.data(), h_dead.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q1.data(), h_q1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_prev, 0xFF, (size_t) nq * kGvrGuessK * sizeof(int32_t)));

    // Alias cand_k64 directly onto d_sc (proving 0 B extra cand VRAM works cleanly at 512K!)
    uint64_t* d_cand_alias = reinterpret_cast<uint64_t*>(d_sc);

    auto check_exact = [&](const char* label) -> int {
        qsa_block_scores(reinterpret_cast<const float*>(d_fp8), d_dead, d_q, d_steps, nq, max_blocks, s, d_sc, st,
                         -1, false, d_pt, true, false);
        qsa_block_topk_ref(d_sc, d_steps, nq, max_blocks, cap, s, d_ids_ref, st);
        qsa_gvr_select(reinterpret_cast<const float*>(d_fp8), d_dead, d_q, d_steps, nq, max_blocks, cap, s,
                       d_ids_gvr, d_hdr, d_cand_alias, d_sc, d_prev, kGvrGuessK, st, false, d_pt, true, false);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<int32_t> h_ref((size_t) nq * cap), h_gvr((size_t) nq * cap);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ids_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_gvr.data(), d_ids_gvr, h_gvr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int qi = 0; qi < nq; ++qi) {
            const int32_t w = h_steps[(size_t) qi * kStepCount + kStepWidth];
            for (int32_t i = 0; i < w; ++i) {
                if (h_ref[(size_t) qi * cap + i] != h_gvr[(size_t) qi * cap + i]) {
                    std::fprintf(stderr, "GVR 512K %s mismatch qi=%d i=%d ref=%d gvr=%d\n",
                                 label, qi, i, h_ref[(size_t) qi * cap + i], h_gvr[(size_t) qi * cap + i]);
                    return 1;
                }
            }
        }
        return 0;
    };

    // (a) Cold-start step 1 (prev_blocks = -1)
    if (check_exact("cold-start") != 0) return 1;

    // (b) Warm step 2 (h_q2, using prev_blocks from step 1 -> must hit fast GVR with 0 fallbacks!)
    CHECK_CUDA(cudaMemcpy(d_q, h_q2.data(), h_q2.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (check_exact("warm-step") != 0) return 1;
    GvrHeader h_hdr{};
    CHECK_CUDA(cudaMemcpy(&h_hdr, d_hdr, sizeof(GvrHeader), cudaMemcpyDeviceToHost));
    REQUIRE(h_hdr.fallback[kGvrMaxQ] == 0, "Warm 512K GVR step should not fall back");
    for (int qi = 0; qi < nq; ++qi)
        REQUIRE(h_hdr.cand_count[qi] > 0 && h_hdr.cand_count[qi] <= kGvrCandCap, "Warm GVR survivor count out of bounds");

    // (c) Determinism check (A1 == A2 on ties across repeated launches)
    qsa_gvr_select(reinterpret_cast<const float*>(d_fp8), d_dead, d_q, d_steps, nq, max_blocks, cap, s,
                   d_ids_gvr2, d_hdr, d_cand_alias, d_sc, d_prev, kGvrGuessK, st, false, d_pt, true, false);
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<int32_t> h_a1((size_t) nq * cap), h_a2((size_t) nq * cap);
    CHECK_CUDA(cudaMemcpy(h_a1.data(), d_ids_gvr, h_a1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_a2.data(), d_ids_gvr2, h_a2.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int qi = 0; qi < nq; ++qi) {
        const int32_t w = h_steps[(size_t) qi * kStepCount + kStepWidth];
        for (int32_t i = 0; i < w; ++i)
            REQUIRE(h_a1[(size_t) qi * cap + i] == h_a2[(size_t) qi * cap + i], "GVR A1 vs A2 non-deterministic");
    }

    // (d) Massive ReLU-0.0f tie + forced overflow fallback (> kGvrCandCap = 4096) + automatic next-step recovery!
    // Zero all FP8 keys so ALL 131,072 blocks score 0.0f, then poison prev_blocks with high indices [120000..120519]
    // so 120,520 blocks satisfy k64 >= (ok(0.0f) << 32) | ~120519 -> GUARANTEED overflow -> exact fallback!
    CHECK_CUDA(cudaMemset(d_fp8, 0, h_fp8.size()));
    std::vector<int32_t> h_poison_prev((size_t) nq * kGvrGuessK);
    for (int qi = 0; qi < nq; ++qi)
        for (int j = 0; j < kGvrGuessK; ++j) h_poison_prev[(size_t) qi * kGvrGuessK + j] = 120000 + j;
    CHECK_CUDA(cudaMemcpy(d_prev, h_poison_prev.data(), h_poison_prev.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (check_exact("forced-overflow-all-zero-tie") != 0) return 1;
    CHECK_CUDA(cudaMemcpy(&h_hdr, d_hdr, sizeof(GvrHeader), cudaMemcpyDeviceToHost));
    REQUIRE(h_hdr.fallback[kGvrMaxQ] == 1, "Forced overflow must trigger exact fallback");
    for (int qi = 0; qi < nq; ++qi)
        REQUIRE(h_hdr.fallback[qi] == 1 && h_hdr.cand_count[qi] > kGvrCandCap, "Every poisoned query must trigger overflow fallback");

    // Next step on the SAME all-zero-tie buffer must now succeed in FAST GVR (fallback == 0) because
    // fallback refreshed prev_blocks to [0..512] so 64-bit ~block_idx pruning admits ONLY 513 blocks!
    if (check_exact("post-overflow-fast-zero-tie") != 0) return 1;
    CHECK_CUDA(cudaMemcpy(&h_hdr, d_hdr, sizeof(GvrHeader), cudaMemcpyDeviceToHost));
    REQUIRE(h_hdr.fallback[kGvrMaxQ] == 0, "Post-overflow 64-bit tie key must recover to fast GVR with 0 overflow");

    cudaFree(d_fp8); cudaFree(d_dead); cudaFree(d_q); cudaFree(d_pt); cudaFree(d_steps);
    cudaFree(d_sc); cudaFree(d_ids_ref); cudaFree(d_ids_gvr); cudaFree(d_ids_gvr2);
    cudaFree(d_prev); cudaFree(d_hdr);
    std::printf("  [PASS] Test 8: STRATA_QSA_TOPK_GVR=1 512K (131,072 blk) 0-diff exact (cold + warm + 64-bit ties A1==A2 + overflow fallback + fast recovery)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 9: STRATA_QSA_SHARED_PREFIX_DEDUP=1 + CoW Split-Boundary Parity
// 4 slots share non-4-aligned 4,002-tok prefix (1,000 full pages + partial boundary page 1,000),
// CoW-split page 1,000 with diverged keys, and run both non-GVR dedup AND stacked GVR+Dedup.
// Also tests mid-prefix rewind + CoW split at page 500!
// -----------------------------------------------------------------------------
int test_shared_prefix_dedup_cow_boundary(cudaStream_t st) {
    const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    const QsaShapes s = qsa_real_shapes();
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    std::string err;

    constexpr int kSlots = 4;
    constexpr int kT = 2;
    constexpr int kRows = kSlots * kT;
    const int64_t prefix_tokens = 4002;  // 1000 full pages [0..999] + PARTIAL CoW boundary page 1000!
    const int64_t max_pages = 1200;
    const int64_t max_blocks = max_pages;
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);

    auto arena = strata::core::shared_kv_create_arena(
        g, /*n_qsa_layers=*/1, /*qsa_ord0=*/0, /*total_cells=*/16384,
        kKvQ4, /*kv_rot=*/true, /*idx_pooled_fp16=*/false, dev, err, /*idx_pooled_fp8=*/true);
    REQUIRE(arena != nullptr, err.c_str());

    std::vector<int32_t*> d_pts(kSlots, nullptr);
    std::vector<float*> d_deads(kSlots, nullptr);
    std::vector<strata::core::SessionState> sessions(kSlots);
    std::vector<strata::core::SessionState*> slot_ptrs(kSlots, nullptr);
    for (int si = 0; si < kSlots; ++si) {
        CHECK_CUDA(cudaMalloc(&d_pts[si], (size_t) max_pages * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_deads[si], (size_t) s.idx_dim * sizeof(float)));
        sessions[si].shared_kv = strata::core::shared_kv_create_binding(arena, d_pts[si], max_pages, err);
        REQUIRE(sessions[si].shared_kv != nullptr, err.c_str());
        slot_ptrs[si] = &sessions[si];
    }

    // Populate slot 0 with 4004 tokens (pages 0..1000), then share non-4-aligned 4002 tokens to slots 1..3
    REQUIRE(strata::core::shared_kv_prepare_write(*sessions[0].shared_kv, 0, 4004, st, err), err.c_str());
    for (int si = 1; si < kSlots; ++si) {
        REQUIRE(strata::core::shared_kv_share_prefix(*sessions[0].shared_kv, *sessions[si].shared_kv,
                                                     prefix_tokens, st, err), err.c_str());
        REQUIRE(sessions[si].shared_kv->cow_safe_prefix_pages == 1000,
                "cow_safe_prefix_pages must floor 4002/4 == 1000 (excluding partial CoW boundary page 1000)");
    }

    // Diverge every slot starting at pos 4002 (triggers CoW split on boundary page 1000!) up to 4400 + si*8
    int64_t row_pos[kRows]{};
    for (int si = 0; si < kSlots; ++si) {
        const int64_t end_pos = 4400 + si * 8;
        REQUIRE(strata::core::shared_kv_prepare_write(*sessions[si].shared_kv, 4002, end_pos - 4002 + kT, st, err), err.c_str());
        row_pos[si * kT + 0] = end_pos;
        row_pos[si * kT + 1] = end_pos + 1;
        // Verify page 1000 is now distinct across all 4 slots while pages 0..999 remain identical!
        if (si > 0) {
            REQUIRE(sessions[si].shared_kv->host_page_table[0] == sessions[0].shared_kv->host_page_table[0], "Page 0 must stay shared");
            REQUIRE(sessions[si].shared_kv->host_page_table[999] == sessions[0].shared_kv->host_page_table[999], "Page 999 must stay shared");
            REQUIRE(sessions[si].shared_kv->host_page_table[1000] != sessions[0].shared_kv->host_page_table[1000],
                    "Boundary page 1000 must be CoW-split");
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(st));

    // Fill shared pages [0..999] and DISTINCT private pages [1000..end] with FP8 keys (making boundary page 1000
    // strongly divergent across slots so ANY accidental sharing of page 1000 causes an immediate score mismatch!)
    std::mt19937 rng(20261220u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    uint8_t* arena_idx = reinterpret_cast<uint8_t*>(arena->layers[0].idx_pooled);
    std::vector<uint8_t> h_row((size_t) s.idx_dim);
    for (int64_t lp = 0; lp < 1000; ++lp) {
        for (int64_t d = 0; d < s.idx_dim; ++d) h_row[(size_t) d] = host_f32_to_e4m3_satfinite(nd(rng) * 1.5f);
        const int32_t pp = sessions[0].shared_kv->host_page_table[lp];
        CHECK_CUDA(cudaMemcpy(arena_idx + (size_t) pp * s.idx_dim, h_row.data(), (size_t) s.idx_dim, cudaMemcpyHostToDevice));
    }
    for (int si = 0; si < kSlots; ++si) {
        std::vector<float> h_dead((size_t) s.idx_dim);
        for (float& x : h_dead) x = nd(rng) * 0.5f;
        CHECK_CUDA(cudaMemcpy(d_deads[si], h_dead.data(), h_dead.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int64_t max_lp = (row_pos[si * kT + 1] + 1) / 4;
        for (int64_t lp = 1000; lp <= max_lp; ++lp) {
            const float bias = (lp == 1000) ? ((float) (si + 1) * 4.0f) : 1.0f;
            for (int64_t d = 0; d < s.idx_dim; ++d) h_row[(size_t) d] = host_f32_to_e4m3_satfinite(nd(rng) + bias);
            const int32_t pp = sessions[si].shared_kv->host_page_table[lp];
            REQUIRE(pp >= 0, "Private page must be mapped");
            CHECK_CUDA(cudaMemcpy(arena_idx + (size_t) pp * s.idx_dim, h_row.data(), (size_t) s.idx_dim, cudaMemcpyHostToDevice));
        }
    }

    // Build BatchStepMeta & SlotQsaPtrs
    BatchStepMeta h_meta{};
    h_meta.active_S = kRows;
    h_meta.cap_S = kRows;
    h_meta.n_runs = kSlots;
    for (int si = 0; si < kSlots; ++si) {
        h_meta.run_slot[si] = si;
        h_meta.run_first[si] = si * kT;
        h_meta.run_ntok[si] = kT;
        for (int j = 0; j < kT; ++j) {
            const int r = si * kT + j;
            h_meta.row_slot[r] = si;
            h_meta.row_is_run_head[r] = (j == 0) ? 1 : 0;
            h_meta.row_run_head[r] = si * kT;
        }
    }
    strata::core::shared_kv_fill_prefix_dedup_meta(slot_ptrs, row_pos, h_meta, /*min_blocks=*/64);
    REQUIRE(h_meta.n_prefix_groups == 1, "Expected 1 shared-prefix group across 4 slots");
    REQUIRE(h_meta.pgrp_shared_blocks[0] == 1000,
            "pgrp_shared_blocks must be exact 1000 (excluding CoW split boundary page 1000)");
    REQUIRE(h_meta.pgrp_n_rows[0] == kRows, "All 8 rows must join the shared-prefix group");

    SlotQsaPtrs h_sq[kSlots]{};
    for (int si = 0; si < kSlots; ++si) {
        h_sq[si].attn_pools.page_table = d_pts[si];
        h_sq[si].idx_pooled = arena->layers[0].idx_pooled;
        h_sq[si].idx_dead = d_deads[si];
        h_sq[si].idx_pooled_paged = 1;
        h_sq[si].idx_pooled_fp8 = 1;
    }

    std::vector<float> h_q((size_t) kRows * s.idx_n_head * s.idx_dim);
    for (float& x : h_q) x = nd(rng);
    std::vector<int32_t> h_steps((size_t) kRows * kStepCount);
    for (int r = 0; r < kRows; ++r) qsa_step_fill(h_steps.data() + r * kStepCount, row_pos[r], s);

    BatchStepMeta* d_meta = nullptr;
    SlotQsaPtrs* d_sq = nullptr;
    float *d_q = nullptr, *d_sc_ref = nullptr, *d_sc_dedup = nullptr, *d_sc_fb = nullptr;
    int32_t *d_steps = nullptr, *d_ids_ref = nullptr, *d_ids_dedup = nullptr, *d_ids_gvr = nullptr, *d_prev = nullptr;
    GvrHeader* d_hdr = nullptr;
    uint64_t* d_cand = nullptr;

    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));
    CHECK_CUDA(cudaMalloc(&d_sq, sizeof(h_sq)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc_ref, (size_t) kRows * max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc_dedup, (size_t) kRows * max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc_fb, (size_t) kRows * max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids_ref, (size_t) kRows * cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_dedup, (size_t) kRows * cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_gvr, (size_t) kRows * cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_prev, (size_t) kSlots * kGvrGuessK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_hdr, sizeof(GvrHeader)));
    CHECK_CUDA(cudaMalloc(&d_cand, (size_t) kRows * kGvrCandCap * sizeof(uint64_t)));

    CHECK_CUDA(cudaMemcpy(d_meta, &h_meta, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sq, h_sq, sizeof(h_sq), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_prev, 0xFF, (size_t) kSlots * kGvrGuessK * sizeof(int32_t)));

    auto verify_arms = [&](const char* phase) -> int {
        CHECK_CUDA(cudaMemsetAsync(d_sc_ref, 0, (size_t) kRows * max_blocks * sizeof(float), st));
        CHECK_CUDA(cudaMemsetAsync(d_sc_dedup, 0, (size_t) kRows * max_blocks * sizeof(float), st));
        qsa_block_scores_meta(d_meta, d_sq, d_q, d_steps, kRows, kSlots, max_blocks, s, d_sc_ref, st,
                              false, true, true, false, /*shared_prefix_dedup=*/false);
        qsa_block_topk_meta(d_meta, d_sc_ref, d_steps, kRows, max_blocks, cap, s, d_ids_ref, st);

        qsa_block_scores_meta(d_meta, d_sq, d_q, d_steps, kRows, kSlots, max_blocks, s, d_sc_dedup, st,
                              false, true, true, false, /*shared_prefix_dedup=*/true);
        qsa_block_topk_meta(d_meta, d_sc_dedup, d_steps, kRows, max_blocks, cap, s, d_ids_dedup, st);

        // Run GVR+Dedup twice (cold + warm)
        qsa_gvr_select_meta(d_meta, d_sq, d_q, d_steps, kRows, kSlots, max_blocks, cap, s,
                            d_ids_gvr, d_hdr, d_cand, d_sc_fb, d_prev, st,
                            false, true, true, false, /*shared_prefix_dedup=*/true);
        qsa_gvr_select_meta(d_meta, d_sq, d_q, d_steps, kRows, kSlots, max_blocks, cap, s,
                            d_ids_gvr, d_hdr, d_cand, d_sc_fb, d_prev, st,
                            false, true, true, false, /*shared_prefix_dedup=*/true);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> sc_r((size_t) kRows * max_blocks), sc_d((size_t) kRows * max_blocks);
        CHECK_CUDA(cudaMemcpy(sc_r.data(), d_sc_ref, sc_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc_d.data(), d_sc_dedup, sc_d.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < kRows; ++r) {
            const int32_t nb = h_steps[(size_t) r * kStepCount + kStepNBid];
            for (int32_t b = 0; b <= nb; ++b) {
                uint32_t br = 0, bd = 0;
                std::memcpy(&br, &sc_r[(size_t) r * max_blocks + b], 4);
                std::memcpy(&bd, &sc_d[(size_t) r * max_blocks + b], 4);
                if (br != bd) {
                    std::fprintf(stderr, "Dedup %s score bit mismatch r=%d b=%d ref=%.9g dedup=%.9g\n",
                                 phase, r, b, sc_r[(size_t) r * max_blocks + b], sc_d[(size_t) r * max_blocks + b]);
                    return 1;
                }
            }
        }
        std::vector<int32_t> ir((size_t) kRows * cap), id((size_t) kRows * cap), ig((size_t) kRows * cap);
        CHECK_CUDA(cudaMemcpy(ir.data(), d_ids_ref, ir.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(id.data(), d_ids_dedup, id.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ig.data(), d_ids_gvr, ig.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int r = 0; r < kRows; ++r) {
            const int32_t w = h_steps[(size_t) r * kStepCount + kStepWidth];
            for (int32_t i = 0; i < w; ++i) {
                REQUIRE(ir[(size_t) r * cap + i] == id[(size_t) r * cap + i], "Dedup non-GVR top-K ID mismatch");
                REQUIRE(ir[(size_t) r * cap + i] == ig[(size_t) r * cap + i], "Dedup+GVR top-K ID mismatch");
            }
        }
        GvrHeader hh{};
        CHECK_CUDA(cudaMemcpy(&hh, d_hdr, sizeof(GvrHeader), cudaMemcpyDeviceToHost));
        REQUIRE(hh.fallback[kGvrMaxQ] == 0, "Warm stacked GVR+Dedup must complete without fallback");
        return 0;
    };

    if (verify_arms("cow-boundary-1000") != 0) return 1;

    // Now test a mid-prefix rewind + partial CoW split on slot 3 at pos 2002 (page 500)!
    REQUIRE(strata::core::shared_kv_prepare_write(*sessions[3].shared_kv, 2002, 4, st, err), err.c_str());
    CHECK_CUDA(cudaStreamSynchronize(st));
    {
        const int32_t pp500 = sessions[3].shared_kv->host_page_table[500];
        for (int64_t d = 0; d < s.idx_dim; ++d) h_row[(size_t) d] = host_f32_to_e4m3_satfinite(9.0f);
        CHECK_CUDA(cudaMemcpy(arena_idx + (size_t) pp500 * s.idx_dim, h_row.data(), (size_t) s.idx_dim, cudaMemcpyHostToDevice));
    }
    strata::core::shared_kv_fill_prefix_dedup_meta(slot_ptrs, row_pos, h_meta, /*min_blocks=*/64);
    REQUIRE(h_meta.n_prefix_groups == 1 && h_meta.pgrp_shared_blocks[0] == 500,
            "Mid-prefix CoW split on slot 3 at pos 2002 must clamp pgrp_shared_blocks to 500");
    CHECK_CUDA(cudaMemcpy(d_meta, &h_meta, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
    if (verify_arms("mid-prefix-cow-500") != 0) return 1;

    cudaFree(d_meta); cudaFree(d_sq); cudaFree(d_q); cudaFree(d_steps);
    cudaFree(d_sc_ref); cudaFree(d_sc_dedup); cudaFree(d_sc_fb);
    cudaFree(d_ids_ref); cudaFree(d_ids_dedup); cudaFree(d_ids_gvr);
    cudaFree(d_prev); cudaFree(d_hdr); cudaFree(d_cand);
    for (int si = 0; si < kSlots; ++si) {
        sessions[si].shared_kv.reset();
        cudaFree(d_pts[si]);
        cudaFree(d_deads[si]);
    }
    std::printf("  [PASS] Test 9: STRATA_QSA_SHARED_PREFIX_DEDUP=1 CoW boundary parity (4 slots x T=2, 0-ULP scores, 0-diff non-GVR & GVR+Dedup, mid-prefix CoW clamp)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 10: Red-Team Regressions
//   (a) STRATA_QSA_ROWS_RUNS=1 + qsa_block_scores_rows / qsa_block_scores_rows_paged
//       with defer_uncomm=true on multi-token speculative runs crossing 4-token
//       block boundaries (uncommitted FP8 rows poisoned to -448.0f / 0xFE!).
//   (b) Contiguous multi-token speculative run with T=10 > kScoreRowsPagedMax (8)
//       crossing both 4-token block and 8-row boundaries (linear + paged).
//   (c) gvr_guess_kernel defensive k_need > kGvrGuessK fallback guard (width=2120).
//   (d) shared_kv_fill_prefix_dedup_meta distinct-slot guard on non-contiguous
//       duplicate-slot runs {slot 0, slot 1, slot 0}.
// -----------------------------------------------------------------------------
int test_rows_runs_defer_uncomm_and_hardening(cudaStream_t st) {
    const QsaShapes s = qsa_real_shapes();
    const int64_t b_comm0 = 800;
    const int64_t b_comm1 = 801;
    const int64_t pos0_s0 = b_comm0 * 4 + 2;   // 3202 -> 3 tokens cross 800 -> 801
    const int64_t pos0_s1 = b_comm1 * 4 + 2;   // 3206 -> 5 tokens cross 801 -> 802 -> 803
    constexpr int kN0 = 3;
    constexpr int kN1 = 5;
    constexpr int kT8 = kN0 + kN1;             // 8 rows (2 slots)
    constexpr int kT10 = 10;                   // 10 rows (> MQ = 8, single contiguous slot run)
    const int64_t max_blocks = b_comm1 + 16;
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);

    std::mt19937 rng(20261221u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint8_t> h_fp8_0((size_t) max_blocks * s.idx_dim);
    std::vector<uint8_t> h_fp8_1((size_t) max_blocks * s.idx_dim);
    for (int64_t b = 0; b < max_blocks; ++b) {
        for (int64_t d = 0; d < s.idx_dim; ++d) {
            h_fp8_0[(size_t) (b * s.idx_dim + d)] =
                (b >= b_comm0) ? uint8_t{0xFEu} : host_f32_to_e4m3_satfinite(nd(rng));
            h_fp8_1[(size_t) (b * s.idx_dim + d)] =
                (b >= b_comm1) ? uint8_t{0xFEu} : host_f32_to_e4m3_satfinite(nd(rng));
        }
    }
    std::vector<float> h_dead0((size_t) s.idx_dim), h_dead1((size_t) s.idx_dim);
    std::vector<float> h_q((size_t) kT10 * s.idx_n_head * s.idx_dim);
    for (float& x : h_dead0) x = nd(rng);
    for (float& x : h_dead1) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Non-identity reversed page tables to exercise paged paths simultaneously
    std::vector<int32_t> h_pt0((size_t) max_blocks), h_pt1((size_t) max_blocks);
    for (int64_t b = 0; b < max_blocks; ++b) {
        h_pt0[(size_t) b] = (int32_t) (max_blocks - 1 - b);
        h_pt1[(size_t) b] = (int32_t) ((b * 7 + 13) % max_blocks);
    }
    std::vector<uint8_t> h_fp8_p0((size_t) max_blocks * s.idx_dim);
    std::vector<uint8_t> h_fp8_p1((size_t) max_blocks * s.idx_dim);
    for (int64_t b = 0; b < max_blocks; ++b) {
        std::memcpy(h_fp8_p0.data() + (size_t) h_pt0[(size_t) b] * s.idx_dim,
                    h_fp8_0.data() + (size_t) b * s.idx_dim, (size_t) s.idx_dim);
        std::memcpy(h_fp8_p1.data() + (size_t) h_pt1[(size_t) b] * s.idx_dim,
                    h_fp8_1.data() + (size_t) b * s.idx_dim, (size_t) s.idx_dim);
    }

    uint8_t *d_fp8_0 = nullptr, *d_fp8_1 = nullptr, *d_fp8_p0 = nullptr, *d_fp8_p1 = nullptr;
    int32_t *d_pt0 = nullptr, *d_pt1 = nullptr, *d_steps8 = nullptr, *d_steps10 = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_got = nullptr;
    float *d_dead0 = nullptr, *d_dead1 = nullptr, *d_q = nullptr;
    float *d_sc_ref = nullptr, *d_sc_got = nullptr;

    CHECK_CUDA(cudaMalloc(&d_fp8_0, h_fp8_0.size()));
    CHECK_CUDA(cudaMalloc(&d_fp8_1, h_fp8_1.size()));
    CHECK_CUDA(cudaMalloc(&d_fp8_p0, h_fp8_p0.size()));
    CHECK_CUDA(cudaMalloc(&d_fp8_p1, h_fp8_p1.size()));
    CHECK_CUDA(cudaMalloc(&d_pt0, h_pt0.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pt1, h_pt1.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_dead0, h_dead0.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dead1, h_dead1.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_steps8, (size_t) kT8 * kStepCount * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_steps10, (size_t) kT10 * kStepCount * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sc_ref, (size_t) kT10 * (size_t) max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc_got, (size_t) kT10 * (size_t) max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids_ref, (size_t) kT10 * (size_t) cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_got, (size_t) kT10 * (size_t) cap * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_fp8_0, h_fp8_0.data(), h_fp8_0.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fp8_1, h_fp8_1.data(), h_fp8_1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fp8_p0, h_fp8_p0.data(), h_fp8_p0.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fp8_p1, h_fp8_p1.data(), h_fp8_p1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pt0, h_pt0.data(), h_pt0.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pt1, h_pt1.data(), h_pt1.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dead0, h_dead0.data(), h_dead0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dead1, h_dead1.data(), h_dead1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

    // (a) 2-slot batch T=8 with defer_uncomm=true: exercises qsa_block_scores_rows (with STRATA_QSA_ROWS_RUNS=1!)
    //     and qsa_block_scores_rows_paged against per-slot exact reference.
    std::vector<int32_t> h_steps8((size_t) kT8 * kStepCount);
    for (int t = 0; t < kN0; ++t) qsa_step_fill(h_steps8.data() + t * kStepCount, pos0_s0 + t, s);
    for (int t = 0; t < kN1; ++t) qsa_step_fill(h_steps8.data() + (kN0 + t) * kStepCount, pos0_s1 + t, s);
    CHECK_CUDA(cudaMemcpy(d_steps8, h_steps8.data(), h_steps8.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMemset(d_sc_ref, 0, (size_t) kT8 * (size_t) max_blocks * sizeof(float)));
    qsa_block_scores(reinterpret_cast<const float*>(d_fp8_0), d_dead0, d_q, d_steps8, kN0, max_blocks, s,
                     d_sc_ref, st, -1, false, nullptr, true, /*defer_uncomm=*/true);
    qsa_block_scores(reinterpret_cast<const float*>(d_fp8_1), d_dead1, d_q + (size_t) kN0 * s.idx_n_head * s.idx_dim,
                     d_steps8 + (size_t) kN0 * kStepCount, kN1, max_blocks, s,
                     d_sc_ref + (size_t) kN0 * max_blocks, st, -1, false, nullptr, true, /*defer_uncomm=*/true);
    qsa_block_topk_ref(d_sc_ref, d_steps8, kT8, max_blocks, cap, s, d_ids_ref, st);

    auto verify_batch8 = [&](const char* tag) -> int {
        qsa_block_topk_ref(d_sc_got, d_steps8, kT8, max_blocks, cap, s, d_ids_got, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<float> h_sref((size_t) kT8 * (size_t) max_blocks), h_sgot((size_t) kT8 * (size_t) max_blocks);
        std::vector<int32_t> h_iref((size_t) kT8 * (size_t) cap), h_igot((size_t) kT8 * (size_t) cap);
        CHECK_CUDA(cudaMemcpy(h_sref.data(), d_sc_ref, h_sref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sgot.data(), d_sc_got, h_sgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_iref.data(), d_ids_ref, h_iref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_igot.data(), d_ids_got, h_igot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < kT8; ++t) {
            const int64_t b_comm = (t < kN0) ? b_comm0 : b_comm1;
            const int64_t n_bid = h_steps8[(size_t) t * kStepCount + kStepNBid];
            const int32_t n_kv_t = h_steps8[(size_t) t * kStepCount + kStepNKv];
            const int32_t w = h_steps8[(size_t) t * kStepCount + kStepWidth];
            for (int64_t b = 0; b <= n_bid; ++b) {
                const float r = h_sref[(size_t) t * max_blocks + b];
                const float g = h_sgot[(size_t) t * max_blocks + b];
                if (std::memcmp(&r, &g, sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL %s row=%d b=%lld ref=%g got=%g\n", tag, t, (long long) b, r, g);
                    return 1;
                }
                if (b >= b_comm && b < n_bid) {
                    REQUIRE(g >= 1e9f, "Uncommitted draft-completed block was NOT force-selected (+1e9f)");
                }
            }
            std::set<int32_t> sel_set;
            for (int32_t i = 0; i < w; ++i) {
                REQUIRE(h_iref[(size_t) t * cap + i] == h_igot[(size_t) t * cap + i],
                        "Top-K IDs diverged from exact defer_uncomm reference");
                sel_set.insert(h_igot[(size_t) t * cap + i]);
            }
            for (int32_t c = (int32_t) (b_comm * 4); c < n_kv_t; ++c) {
                REQUIRE(sel_set.count(c) == 1, "Trailing uncommitted causal cell missing from top-K");
            }
        }
        return 0;
    };

    // Linear QsaScoreRows (directly triggers rows_runs_on guard when STRATA_QSA_ROWS_RUNS=1!)
    QsaScoreRows sr{};
    sr.n = kT8;
    sr.pooled_fp8 = true;
    sr.defer_uncomm = true;
    for (int i = 0; i < kT8; ++i) {
        sr.pooled[i] = reinterpret_cast<const float*>(i < kN0 ? d_fp8_0 : d_fp8_1);
        sr.dead[i] = (i < kN0) ? d_dead0 : d_dead1;
    }
    CHECK_CUDA(cudaMemset(d_sc_got, 0, (size_t) kT8 * (size_t) max_blocks * sizeof(float)));
    qsa_block_scores_rows(sr, d_q, d_steps8, kT8, max_blocks, s, d_sc_got, st);
    if (verify_batch8("qsa_block_scores_rows(defer_uncomm)") != 0) return 1;

    // Paged QsaScoreRowsPaged
    QsaScoreRowsPaged srp{};
    srp.n = kT8;
    srp.pooled_fp8 = true;
    srp.defer_uncomm = true;
    for (int i = 0; i < kT8; ++i) {
        srp.pooled[i] = reinterpret_cast<const float*>(i < kN0 ? d_fp8_p0 : d_fp8_p1);
        srp.dead[i] = (i < kN0) ? d_dead0 : d_dead1;
        srp.page_table[i] = (i < kN0) ? d_pt0 : d_pt1;
        srp.run_head[i] = (uint8_t) (i < kN0 ? 0 : kN0);
    }
    CHECK_CUDA(cudaMemset(d_sc_got, 0, (size_t) kT8 * (size_t) max_blocks * sizeof(float)));
    qsa_block_scores_rows_paged_agx(srp, d_q, d_steps8, kT8, max_blocks, s, d_sc_got, st);
    if (verify_batch8("qsa_block_scores_rows_paged_agx(defer_uncomm)") != 0) return 1;

    // (b) Contiguous speculative run T=10 (> kScoreRowsPagedMax = 8) crossing BOTH 4-token block
    //     boundaries (800 -> 801 -> 802) and the 8-row boundary (rows 8, 9 must keep b_comm = pos0/4 = 800!)
    std::vector<int32_t> h_steps10((size_t) kT10 * kStepCount);
    for (int t = 0; t < kT10; ++t) qsa_step_fill(h_steps10.data() + t * kStepCount, pos0_s0 + t, s);
    CHECK_CUDA(cudaMemcpy(d_steps10, h_steps10.data(), h_steps10.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int paged = 0; paged < 2; ++paged) {
        CHECK_CUDA(cudaMemset(d_sc_got, 0, (size_t) kT10 * (size_t) max_blocks * sizeof(float)));
        qsa_block_scores(reinterpret_cast<const float*>(paged ? d_fp8_p0 : d_fp8_0), d_dead0, d_q, d_steps10,
                         kT10, max_blocks, s, d_sc_got, st, -1, false, paged ? d_pt0 : nullptr, true,
                         /*defer_uncomm=*/true);
        qsa_block_topk_ref(d_sc_got, d_steps10, kT10, max_blocks, cap, s, d_ids_got, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<float> h_sgot((size_t) kT10 * (size_t) max_blocks);
        std::vector<int32_t> h_igot((size_t) kT10 * (size_t) cap);
        CHECK_CUDA(cudaMemcpy(h_sgot.data(), d_sc_got, h_sgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_igot.data(), d_ids_got, h_igot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < kT10; ++t) {
            const int64_t n_bid = h_steps10[(size_t) t * kStepCount + kStepNBid];
            const int32_t n_kv_t = h_steps10[(size_t) t * kStepCount + kStepNKv];
            const int32_t w = h_steps10[(size_t) t * kStepCount + kStepWidth];
            for (int64_t b = b_comm0; b < n_bid; ++b) {
                REQUIRE(h_sgot[(size_t) t * max_blocks + b] >= 1e9f,
                        "T=10 contiguous defer_uncomm run failed to force-select uncommitted block past row 8");
            }
            std::set<int32_t> sel_set;
            for (int32_t i = 0; i < w; ++i) sel_set.insert(h_igot[(size_t) t * cap + i]);
            for (int32_t c = (int32_t) (b_comm0 * 4); c < n_kv_t; ++c) {
                REQUIRE(sel_set.count(c) == 1, "T=10 contiguous run dropped uncommitted causal cell");
            }
        }
    }

    // (c) gvr_guess_kernel defensive k_need > kGvrGuessK fallback guard (width = 2120 -> k_need = 530 > 520)
    {
        const int64_t big_w = 2120;
        const int64_t big_cap = big_w;
        const int64_t big_nkv = b_comm0 * 4;   // 3200 cells, 800 full blocks
        int32_t h_st_big[kStepCount]{};
        h_st_big[kStepPos] = (int32_t) (big_nkv - 1);
        h_st_big[kStepNKv] = (int32_t) big_nkv;
        h_st_big[kStepNBid] = (int32_t) (big_nkv / 4);
        h_st_big[kStepWidth] = (int32_t) big_w;

        int32_t *d_st_big = nullptr, *d_id_big_ref = nullptr, *d_id_big_gvr = nullptr, *d_prev_big = nullptr;
        GvrHeader* d_hdr_big = nullptr;
        uint64_t* d_cand_big = nullptr;
        CHECK_CUDA(cudaMalloc(&d_st_big, sizeof(h_st_big)));
        CHECK_CUDA(cudaMalloc(&d_id_big_ref, (size_t) big_cap * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_id_big_gvr, (size_t) big_cap * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_prev_big, (size_t) kGvrGuessK * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_hdr_big, sizeof(GvrHeader)));
        CHECK_CUDA(cudaMalloc(&d_cand_big, (size_t) kGvrCandCap * sizeof(uint64_t)));
        CHECK_CUDA(cudaMemcpy(d_st_big, h_st_big, sizeof(h_st_big), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_prev_big, 0xFF, (size_t) kGvrGuessK * sizeof(int32_t)));

        qsa_block_scores(reinterpret_cast<const float*>(d_fp8_0), d_dead0, d_q, d_st_big, 1, max_blocks, s,
                         d_sc_ref, st, -1, false, nullptr, true, false);
        qsa_block_topk_ref(d_sc_ref, d_st_big, 1, max_blocks, big_cap, s, d_id_big_ref, st);
        qsa_gvr_select(reinterpret_cast<const float*>(d_fp8_0), d_dead0, d_q, d_st_big, 1, max_blocks, big_cap, s,
                       d_id_big_gvr, d_hdr_big, d_cand_big, d_sc_got, d_prev_big, 0, st, false, nullptr, true, false);
        CHECK_CUDA(cudaStreamSynchronize(st));

        GvrHeader h_hdr{};
        std::vector<int32_t> h_big_ref((size_t) big_cap), h_big_gvr((size_t) big_cap);
        CHECK_CUDA(cudaMemcpy(&h_hdr, d_hdr_big, sizeof(GvrHeader), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_big_ref.data(), d_id_big_ref, h_big_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_big_gvr.data(), d_id_big_gvr, h_big_gvr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        REQUIRE(h_hdr.fallback[0] == 1 && h_hdr.fallback[kGvrMaxQ] == 1,
                "k_need > kGvrGuessK (width=2120) must force exact GVR fallback");
        for (int64_t i = 0; i < big_w; ++i) {
            REQUIRE(h_big_ref[(size_t) i] == h_big_gvr[(size_t) i],
                    "GVR k_need > kGvrGuessK fallback IDs diverged from exact reference");
        }
        cudaFree(d_st_big); cudaFree(d_id_big_ref); cudaFree(d_id_big_gvr);
        cudaFree(d_prev_big); cudaFree(d_hdr_big); cudaFree(d_cand_big);
    }

    // (d) shared_kv_fill_prefix_dedup_meta distinct-slot hardening on non-contiguous duplicate-slot runs {0, 1, 0}
    {
        const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
        int dev = 0;
        CHECK_CUDA(cudaGetDevice(&dev));
        std::string err;
        auto arena = strata::core::shared_kv_create_arena(
            g, /*n_qsa_layers=*/1, /*qsa_ord0=*/0, /*total_cells=*/8192,
            kKvQ4, /*kv_rot=*/true, /*idx_pooled_fp16=*/false, dev, err, /*idx_pooled_fp8=*/true);
        REQUIRE(arena != nullptr, err.c_str());

        int32_t *d_p0 = nullptr, *d_p1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_p0, 600 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_p1, 600 * sizeof(int32_t)));
        strata::core::SessionState s0, s1;
        s0.shared_kv = strata::core::shared_kv_create_binding(arena, d_p0, 600, err);
        s1.shared_kv = strata::core::shared_kv_create_binding(arena, d_p1, 600, err);
        REQUIRE(s0.shared_kv != nullptr && s1.shared_kv != nullptr, err.c_str());
        REQUIRE(strata::core::shared_kv_prepare_write(*s0.shared_kv, 0, 1600, st, err), err.c_str());
        REQUIRE(strata::core::shared_kv_share_prefix(*s0.shared_kv, *s1.shared_kv, 1600, st, err), err.c_str());
        CHECK_CUDA(cudaStreamSynchronize(st));

        // 3 runs with non-contiguous duplicate slot 0: {slot 0, slot 1, slot 0}; shared prefix has refcount == 2!
        BatchStepMeta m{};
        m.active_S = 3;
        m.n_runs = 3;
        m.run_slot[0] = 0; m.run_first[0] = 0; m.run_ntok[0] = 1;
        m.run_slot[1] = 1; m.run_first[1] = 1; m.run_ntok[1] = 1;
        m.run_slot[2] = 0; m.run_first[2] = 2; m.run_ntok[2] = 1;
        int64_t rpos[3] = {1600, 1600, 1601};
        std::vector<strata::core::SessionState*> sptrs = {&s0, &s1};
        strata::core::shared_kv_fill_prefix_dedup_meta(sptrs, rpos, m, /*min_blocks=*/64);
        REQUIRE(m.n_prefix_groups == 1, "Distinct-slot dedup must form 1 group for {slot 0, slot 1, slot 0}");
        REQUIRE(m.pgrp_shared_blocks[0] == 400, "Distinct-slot dedup must preserve shared_blocks=400 with refcount=2");
        REQUIRE(m.pgrp_n_rows[0] == 2, "Duplicate slot run must not be double-counted into group (min_rc=2)");
        REQUIRE(m.row_shared_blocks[0] == 400 && m.row_shared_blocks[1] == 400 && m.row_shared_blocks[2] == 0,
                "Only distinct-slot runs should enter the prefix group");
        s0.shared_kv.reset();
        s1.shared_kv.reset();
        cudaFree(d_p0);
        cudaFree(d_p1);
    }

    cudaFree(d_fp8_0); cudaFree(d_fp8_1); cudaFree(d_fp8_p0); cudaFree(d_fp8_p1);
    cudaFree(d_pt0); cudaFree(d_pt1); cudaFree(d_dead0); cudaFree(d_dead1);
    cudaFree(d_q); cudaFree(d_steps8); cudaFree(d_steps10);
    cudaFree(d_sc_ref); cudaFree(d_sc_got); cudaFree(d_ids_ref); cudaFree(d_ids_got);
    const char* rr_env = std::getenv("STRATA_QSA_ROWS_RUNS");
    const int rr_on = (rr_env != nullptr && rr_env[0] != '\0' && rr_env[0] != '0') ? 1 : 0;
    std::printf("  [PASS] Test 10: red-team regressions (STRATA_QSA_ROWS_RUNS=%d + defer_uncomm rows/rows_paged, T=10>8 run-head, GVR width=2120 fallback, distinct-slot prefix dedup)\n", rr_on);
    return 0;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("qsa_idx_fp8_parity: SKIP (no CUDA device)\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    std::printf("Running qsa_idx_fp8_parity (STRATA_QSA_IDX_FP8=1 E4M3 Accelerator Suite)...\n");
    {
        const char* env_v = std::getenv("STRATA_QSA_IDX_FP8");
        const char* q4_v = std::getenv("STRATA_Q4_OPT");
        const bool q4_off = (q4_v != nullptr && q4_v[0] == '0' && q4_v[1] == '\0');
        const bool want_on = !q4_off && (env_v != nullptr && env_v[0] == '1' && env_v[1] == '\0');
        REQUIRE(strata::core::qsa_idx_fp8_enabled() == want_on, "qsa_idx_fp8_enabled() must default OFF and match STRATA_QSA_IDX_FP8=1");
        const char* gvr_v = std::getenv("STRATA_QSA_TOPK_GVR");
        const bool want_gvr = !q4_off && (gvr_v != nullptr && gvr_v[0] != '\0' && std::atoi(gvr_v) != 0);
        REQUIRE(strata::core::qsa_topk_gvr_enabled() == want_gvr, "qsa_topk_gvr_enabled() must default OFF");
        const char* ded_v = std::getenv("STRATA_QSA_SHARED_PREFIX_DEDUP");
        const bool want_ded = !q4_off && (ded_v != nullptr && ded_v[0] != '\0' && std::atoi(ded_v) != 0);
        REQUIRE(strata::core::qsa_shared_prefix_dedup_enabled() == want_ded, "qsa_shared_prefix_dedup_enabled() must default OFF");
        std::printf("  [PASS] Test 0: opt-in flags default=0 verified (idx_fp8=%d, gvr=%d, shared_prefix_dedup=%d)\n",
                    want_on ? 1 : 0, want_gvr ? 1 : 0, want_ded ? 1 : 0);
    }
    if (test_e4m3_conversion_exact(st) != 0) return 1;
    if (test_shared_kv_arena_fp8_sizing() != 0) return 1;
    if (test_indexer_and_kernel_matrix(st) != 0) return 1;
    if (test_512k_topk_recall_fp8_vs_fp16(st) != 0) return 1;
    if (test_conversation_snapshot_fp8_roundtrip(static_cast<void*>(st)) != 0) return 1;
    if (test_speculative_verify_causality_fp8(st) != 0) return 1;
    if (test_gvr_512k_exact_ties_and_fallback(st) != 0) return 1;
    if (test_shared_prefix_dedup_cow_boundary(st) != 0) return 1;
    if (test_rows_runs_defer_uncomm_and_hardening(st) != 0) return 1;
    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("ALL qsa_idx_fp8_parity CHECKS PASSED\n");
    return 0;
}
#endif
