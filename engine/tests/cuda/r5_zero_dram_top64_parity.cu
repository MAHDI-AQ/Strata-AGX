// Dedicated 0-ULP Parity, Edge-Case & CUDA-Graph Test for the
// Zero-DRAM Split-Head Top-64 Epilogue (STRATA_SPLIT_HEAD_ZERO_DRAM=1, Q6_K & Q5_K).
//
// Verifies:
//   1. Default opt-in gate: STRATA_SPLIT_HEAD_ZERO_DRAM defaults to 0 when unset.
//   2. Kernel-level 0-ULP bit-exact parity (`dense_i8_tc_bm64_topk64_mmvq` with y=nullptr vs
//      BM64 FP32 `dense_i8_tc_mmvq` + `sample_dist_split_part_slots`) across:
//        - BOTH Q6_K (type 14, IQ3_XXS output head) AND Q5_K (type 13, Q3_K_XXS output head)
//        - T = 1, 4, 8, 12, 16
//        - Odd half_rows: 17, 65, 513, 4097, 16401 (with non-zero vocab_offset)
//        - k_stride = 64, 20, 1
//        - Exhaustive penalties: presence=1.5, frequency=0.5, repeat=1.15 (positive & negative logits),
//          penalty_last_n=64 (incl. history_len > 64 tail slicing & non-zero pen_row_offset)
//   3. Exact tie-breaking (within-tile, cross-tile, cross-subblock, cross-block, +0.0f/-0.0f),
//      NaN / +Inf / -Inf handling, and `nf_half` non-finite flag parity (incl. auto-clear on next finite launch).
//   4. End-to-end `NativeHead::run_verify_split(..., head_logits_dev0=nullptr, skip_argmax=true, zero_dram_topk=true)`
//      CUDA Graph capture + 5x replay with CHANGING penalty histories between replays +
//      `sample_split_dist_topk_{slots,uniform,spec}` for BOTH Q6_K and Q5_K at odd split halves
//      (16385 + 16385 = 32770), plus negative safety gates (penalty_last_n>64 / unstaged pen / bias / top_k>64).
#include "strata/core/native_head.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#ifdef STRATA_Q4_OPT
namespace {

#define CK(call)                                                                                                      \
    do {                                                                                                              \
        cudaError_t _e = (call);                                                                                      \
        if (_e != cudaSuccess) {                                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(_e));        \
            return 1;                                                                                                 \
        }                                                                                                             \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

void fill_valid_q6_k(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    const size_t n_blocks = (size_t) (n_in / 256) * (size_t) n_out;
    buf.resize(n_blocks * 210u);
    uint32_t rng = seed;
    const uint16_t d_pool[4] = {0x3400u, 0x3000u, 0xb000u, 0x2c00u};
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + b * 210u;
        for (int i = 0; i < 192; ++i) p[i] = (uint8_t) (xorshift32(rng) & 0xffu);
        for (int i = 0; i < 16; ++i) {
            int8_t sc = (int8_t) ((int) (xorshift32(rng) % 15u) - 7);
            p[192 + i] = (uint8_t) sc;
        }
        const uint16_t d = d_pool[xorshift32(rng) & 3u];
        p[208] = (uint8_t) (d & 0xffu);
        p[209] = (uint8_t) (d >> 8);
    }
}

void fill_valid_q5_k(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    const size_t n_blocks = (size_t) (n_in / 256) * (size_t) n_out;
    buf.resize(n_blocks * 176u);
    uint32_t rng = seed;
    const uint16_t d_pool[4] = {0x3400u, 0x3000u, 0x2e00u, 0x2c00u};
    const uint16_t m_pool[4] = {0x2c00u, 0x2800u, 0x2400u, 0x0000u};
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + b * 176u;
        const uint16_t d = d_pool[xorshift32(rng) & 3u];
        const uint16_t dmin = m_pool[xorshift32(rng) & 3u];
        p[0] = (uint8_t) (d & 0xffu);
        p[1] = (uint8_t) (d >> 8);
        p[2] = (uint8_t) (dmin & 0xffu);
        p[3] = (uint8_t) (dmin >> 8);
        for (int i = 4; i < 16; ++i) p[i] = (uint8_t) (xorshift32(rng) & 0x3fu);
        for (int i = 16; i < 176; ++i) p[i] = (uint8_t) (xorshift32(rng) & 0xffu);
    }
}

void fill_weights(int type, std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    if (type == 14) fill_valid_q6_k(buf, n_in, n_out, seed);
    else fill_valid_q5_k(buf, n_in, n_out, seed);
}

size_t block_bytes_of(int type) { return type == 14 ? 210u : 176u; }
const char* type_label(int type) { return type == 14 ? "Q6_K" : "Q5_K"; }

// Poison block 0 of `row` with an IEEE FP16 special scale (0x7e00=NaN, 0x7c00=+Inf, 0xfc00=-Inf)
// and deterministic non-zero quants so row dot product produces exact NaN / +Inf / -Inf.
void poison_row_scale(int type, std::vector<uint8_t>& buf, int n_in, int row, uint16_t fp16_scale) {
    const size_t chunks = (size_t) (n_in / 256);
    const size_t bb = block_bytes_of(type);
    uint8_t* p = buf.data() + (size_t) row * chunks * bb;
    if (type == 14) {
        // Q6_K: set all quants to +31 (ql=0xff, qh=0xff -> 63-32=+31) and positive scales +1 so sign follows `d`.
        std::memset(p, 0xff, 192);
        std::memset(p + 192, 1, 16);
        p[208] = (uint8_t) (fp16_scale & 0xffu);
        p[209] = (uint8_t) (fp16_scale >> 8);
    } else {
        // Q5_K: dmin = 0, positive scales = 1, quants = 31 (qs=0xff, qh=0xff), d = fp16_scale.
        p[0] = (uint8_t) (fp16_scale & 0xffu);
        p[1] = (uint8_t) (fp16_scale >> 8);
        p[2] = 0;
        p[3] = 0;
        std::memset(p + 4, 0x01, 12);
        std::memset(p + 16, 0xff, 160);
    }
}

void zero_row_with_sign(int type, std::vector<uint8_t>& buf, int n_in, int row, bool neg_zero) {
    const size_t chunks = (size_t) (n_in / 256);
    const size_t bb = block_bytes_of(type);
    uint8_t* rp = buf.data() + (size_t) row * chunks * bb;
    std::memset(rp, 0, chunks * bb);
    if (type == 14) {
        // Set quants to 32 (q - 32 == 0) and scales 0; sign bit in d controls +0/-0 if any
        for (size_t c = 0; c < chunks; ++c) {
            uint8_t* p = rp + c * bb;
            std::memset(p + 128, 0xaa, 64);  // 2-bit high bits = 2 -> (2<<4)|0 = 32 -> 0
            p[208] = 0;
            p[209] = neg_zero ? 0x80u : 0x00u;
        }
    } else {
        for (size_t c = 0; c < chunks; ++c) {
            uint8_t* p = rp + c * bb;
            p[0] = 0;
            p[1] = neg_zero ? 0x80u : 0x00u;
        }
    }
}

}  // namespace

namespace strata::core {
struct NativeHeadSplitTestPeer {
    static bool init_split(NativeHead& h, int dev0, int peer_dev, const uint8_t* raw, int type, int n_in, int n_out,
                           uint64_t bytes) {
        return h.init_host_bounce_split_from_raw(dev0, peer_dev, raw, type, n_in, n_out, bytes, true);
    }
};
}  // namespace strata::core

namespace {

int run_kernel_parity_for_type(int type, cudaStream_t cs) {
    constexpr int kNIn = 2048;
    constexpr int kPadRows = 16448;  // >= 16384 so dense_i8_tc_mmvq ALWAYS routes to BM64 reference kernels!
    const int max_t = std::min(16, (int) strata::kernels::kVerifyMaxT);
    const size_t chunks = (size_t) (kNIn / 256);
    const size_t rbytes = chunks * block_bytes_of(type);

    std::vector<uint8_t> h_weights;
    fill_weights(type, h_weights, kNIn, kPadRows, type == 14 ? 0x6a09e667u : 0xbb67ae85u);

    // Inject forced exact ties across within-tile, cross-tile, cross-subblock, and cross-block seams!
    const int tie_rows[] = {0, 1, 63, 64, 511, 512, 4095, 4096, 4097, 8191, 8192};
    for (int r : tie_rows) {
        if (r != 0 && r < kPadRows) {
            std::memcpy(h_weights.data() + (size_t) r * rbytes, h_weights.data(), rbytes);
        }
    }
    // Inject +0.0f / -0.0f tie pair
    zero_row_with_sign(type, h_weights, kNIn, 5, false);
    zero_row_with_sign(type, h_weights, kNIn, 7, true);

    void* d_weights = nullptr;
    float* d_mixed = nullptr;
    void* d_xq = nullptr;
    float* d_ref_pad = nullptr;
    float* d_ref_half = nullptr;
    int2 *d_cand_ref = nullptr, *d_cand_zd = nullptr;
    uint32_t *d_nf_ref = nullptr, *d_nf_zd = nullptr;
    strata::kernels::SamplerSlotRow* d_rows = nullptr;

    const int max_nb = (kPadRows + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    const size_t cand_bytes = (size_t) max_t * (size_t) max_nb * 64u * sizeof(int2);
    const size_t nf_words = (size_t) max_t * strata::kernels::kNonfiniteBlocks;

    CK(cudaMalloc(&d_weights, h_weights.size()));
    CK(cudaMemcpy(d_weights, h_weights.data(), h_weights.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**) &d_mixed, (size_t) max_t * kNIn * sizeof(float)));
    CK(cudaMalloc(&d_xq, (size_t) strata::kernels::native_q8_1_bytes(kNIn, max_t)));
    CK(cudaMalloc((void**) &d_ref_pad, (size_t) max_t * kPadRows * sizeof(float)));
    CK(cudaMalloc((void**) &d_ref_half, (size_t) max_t * kPadRows * sizeof(float)));
    CK(cudaMalloc((void**) &d_cand_ref, cand_bytes));
    CK(cudaMalloc((void**) &d_cand_zd, cand_bytes));
    CK(cudaMalloc((void**) &d_nf_ref, nf_words * sizeof(uint32_t)));
    CK(cudaMalloc((void**) &d_nf_zd, nf_words * sizeof(uint32_t)));
    CK(cudaMalloc((void**) &d_rows, (size_t) max_t * sizeof(strata::kernels::SamplerSlotRow)));

    // Strictly positive activation sums on row 0..max_t-1 so poisoned +/-Inf scales keep deterministic sign.
    std::vector<float> h_mixed((size_t) max_t * kNIn);
    uint32_t rng = type == 14 ? 0x13579bdfu : 0x2468ace0u;
    for (int t = 0; t < max_t; ++t) {
        for (int j = 0; j < kNIn; ++j) {
            const float base = ((float) (xorshift32(rng) % 2001u) - 700.0f) * 0.002f;
            h_mixed[(size_t) t * kNIn + j] = base;
        }
    }
    CK(cudaMemcpy(d_mixed, h_mixed.data(), h_mixed.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (!strata::kernels::dense_i8_tc_bm64_topk64_prepare(type, kNIn, kPadRows, max_t)) {
        std::fprintf(stderr, "FAIL %s: dense_i8_tc_bm64_topk64_prepare returned false\n", type_label(type));
        return 1;
    }

    const int test_ts[] = {1, 4, 8, 12, 16};
    const int test_rows[] = {17, 65, 513, 4097, 16401};
    const int test_ks[] = {64, 20, 1};

    for (int T : test_ts) {
        if (T > max_t) continue;
        strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, T, cs);
        if (!strata::kernels::dense_i8_tc_mmvq(type, d_weights, d_xq, d_ref_pad, kNIn, kPadRows, T, cs)) {
            std::fprintf(stderr, "FAIL %s T=%d: reference dense_i8_tc_mmvq returned false\n", type_label(type), T);
            return 1;
        }
        CK(cudaStreamSynchronize(cs));
        std::vector<float> h_pad((size_t) T * kPadRows);
        CK(cudaMemcpy(h_pad.data(), d_ref_pad, h_pad.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int half_rows : test_rows) {
            const int vocab_offset = (half_rows == 16401) ? 16401 : (half_rows == 4097 ? 4097 : 0);
            const int full_vocab = vocab_offset + half_rows;
            const int nb_half = (half_rows + strata::kernels::kDistSplitBlockSpan - 1) /
                                strata::kernels::kDistSplitBlockSpan;

            std::vector<float> h_half((size_t) T * half_rows);
            for (int t = 0; t < T; ++t) {
                std::memcpy(h_half.data() + (size_t) t * half_rows, h_pad.data() + (size_t) t * kPadRows,
                            (size_t) half_rows * sizeof(float));
            }
            CK(cudaMemcpy(d_ref_half, h_half.data(), h_half.size() * sizeof(float), cudaMemcpyHostToDevice));

            for (int k_stride : test_ks) {
                if (k_stride != 64 && (T != 8 || half_rows != 4097)) continue;

                std::vector<strata::kernels::SamplerSlotRow> h_rows((size_t) T);
                for (int t = 0; t < T; ++t) {
                    h_rows[(size_t) t].logits_row = t;
                    h_rows[(size_t) t].out_idx = t;
                    h_rows[(size_t) t].params.greedy = (k_stride == 1);
                    h_rows[(size_t) t].params.temperature = (k_stride == 1) ? 0.0f : 0.7f;
                    h_rows[(size_t) t].params.top_k = k_stride;
                }
                CK(cudaMemcpy(d_rows, h_rows.data(), (size_t) T * sizeof(strata::kernels::SamplerSlotRow),
                              cudaMemcpyHostToDevice));

                const size_t cur_elems = (size_t) T * (size_t) nb_half * (size_t) k_stride;
                CK(cudaMemsetAsync(d_cand_ref, 0x55, cur_elems * sizeof(int2), cs));
                CK(cudaMemsetAsync(d_cand_zd, 0xaa, cur_elems * sizeof(int2), cs));
                CK(cudaMemsetAsync(d_nf_ref, 0xff, (size_t) T * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t), cs));
                CK(cudaMemsetAsync(d_nf_zd, 0xff, (size_t) T * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t), cs));

                if (!strata::kernels::sample_dist_split_part_slots(d_ref_half, half_rows, vocab_offset, full_vocab,
                                                                   d_rows, T, k_stride, nb_half, d_cand_ref, cs)) {
                    std::fprintf(stderr, "FAIL %s T=%d half=%d k=%d: ref part_slots failed\n",
                                 type_label(type), T, half_rows, k_stride);
                    return 1;
                }
                strata::kernels::logits_nonfinite_rows(d_ref_half, T, half_rows, d_nf_ref, cs);

                if (!strata::kernels::dense_i8_tc_bm64_topk64_mmvq(type, d_weights, d_xq, d_cand_zd, d_nf_zd,
                                                                   kNIn, half_rows, vocab_offset, T, k_stride, cs,
                                                                   full_vocab)) {
                    std::fprintf(stderr, "FAIL %s T=%d half=%d k=%d: dense_i8_tc_bm64_topk64_mmvq failed\n",
                                 type_label(type), T, half_rows, k_stride);
                    return 1;
                }
                CK(cudaStreamSynchronize(cs));

                std::vector<int2> h_cref(cur_elems), h_czd(cur_elems);
                CK(cudaMemcpy(h_cref.data(), d_cand_ref, cur_elems * sizeof(int2), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_czd.data(), d_cand_zd, cur_elems * sizeof(int2), cudaMemcpyDeviceToHost));
                for (size_t idx = 0; idx < cur_elems; ++idx) {
                    if (h_cref[idx].x != h_czd[idx].x || h_cref[idx].y != h_czd[idx].y) {
                        const int t = (int) (idx / ((size_t) nb_half * k_stride));
                        const int rem = (int) (idx % ((size_t) nb_half * k_stride));
                        const int b = rem / k_stride;
                        const int r = rem % k_stride;
                        std::fprintf(stderr,
                                     "FAIL %s 0-ULP mismatch T=%d half=%d k=%d (t=%d blk=%d rank=%d): "
                                     "ref=(id=%d bits=0x%08x) zd=(id=%d bits=0x%08x)\n",
                                     type_label(type), T, half_rows, k_stride, t, b, r,
                                     h_cref[idx].x, (unsigned) h_cref[idx].y,
                                     h_czd[idx].x, (unsigned) h_czd[idx].y);
                        return 1;
                    }
                }

                std::vector<uint32_t> h_nfr((size_t) T * strata::kernels::kNonfiniteBlocks);
                std::vector<uint32_t> h_nfz((size_t) T * strata::kernels::kNonfiniteBlocks);
                CK(cudaMemcpy(h_nfr.data(), d_nf_ref, h_nfr.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_nfz.data(), d_nf_zd, h_nfz.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                for (int t = 0; t < T; ++t) {
                    uint32_t or_r = 0, or_z = 0;
                    for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b) {
                        or_r |= h_nfr[(size_t) t * strata::kernels::kNonfiniteBlocks + b];
                        or_z |= h_nfz[(size_t) t * strata::kernels::kNonfiniteBlocks + b];
                    }
                    if ((or_r != 0u) != (or_z != 0u) || or_z != 0u) {
                        std::fprintf(stderr, "FAIL %s T=%d half=%d finite nf mismatch ref=%u zd=%u\n",
                                     type_label(type), T, half_rows, or_r, or_z);
                        return 1;
                    }
                }
            }
        }
    }

    // ---- Exhaustive 0-ULP kernel penalty parity (presence=1.5, frequency=0.5, repeat=1.15, penalty_last_n=64) ----
    {
        constexpr int kHistStride = 80;  // > 64 to prove tail-window slicing matches sampler.cu!
        strata::kernels::Topk64PenaltyTable* d_pen_tbl = nullptr;
        int32_t* d_pen_hist = nullptr;
        CK(cudaMalloc((void**) &d_pen_tbl, sizeof(strata::kernels::Topk64PenaltyTable)));
        CK(cudaMalloc((void**) &d_pen_hist, (size_t) max_t * kHistStride * sizeof(int32_t)));

        const int pen_rows_list[] = {65, 513, 4097, 16401};
        for (int T : test_ts) {
            if (T > max_t) continue;
            strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, T, cs);
            if (!strata::kernels::dense_i8_tc_mmvq(type, d_weights, d_xq, d_ref_pad, kNIn, kPadRows, T, cs)) {
                std::fprintf(stderr, "FAIL %s pen T=%d: ref mmvq failed\n", type_label(type), T);
                return 1;
            }
            CK(cudaStreamSynchronize(cs));
            std::vector<float> h_pad((size_t) T * kPadRows);
            CK(cudaMemcpy(h_pad.data(), d_ref_pad, h_pad.size() * sizeof(float), cudaMemcpyDeviceToHost));

            for (int half_rows : pen_rows_list) {
                const int vocab_offset = (half_rows == 16401) ? 16401 : (half_rows == 4097 ? 4097 : 0);
                const int full_vocab = vocab_offset + half_rows;
                const int nb_half = (half_rows + strata::kernels::kDistSplitBlockSpan - 1) /
                                    strata::kernels::kDistSplitBlockSpan;

                std::vector<float> h_half((size_t) T * half_rows);
                for (int t = 0; t < T; ++t) {
                    std::memcpy(h_half.data() + (size_t) t * half_rows, h_pad.data() + (size_t) t * kPadRows,
                                (size_t) half_rows * sizeof(float));
                }
                CK(cudaMemcpy(d_ref_half, h_half.data(), h_half.size() * sizeof(float), cudaMemcpyHostToDevice));

                std::vector<int32_t> h_hist((size_t) T * kHistStride, -1);
                std::vector<strata::kernels::SamplerSlotRow> h_rows((size_t) T);
                strata::kernels::Topk64PenaltyTable h_tbl{};
                h_tbl.active_mask = 0u;
                // Test non-zero pen_row_offset when T <= 8 to exercise chunked head slices.
                const int pen_row_off = (T <= 8 && half_rows == 4097) ? 4 : 0;

                for (int t = 0; t < T; ++t) {
                    // Find highest positive and negative logits in this half so repeat_penalty hits BOTH signs!
                    std::vector<std::pair<float, int>> pos_cands, neg_cands;
                    pos_cands.reserve((size_t) half_rows);
                    neg_cands.reserve((size_t) half_rows);
                    const float* rowp = h_half.data() + (size_t) t * half_rows;
                    for (int r = 0; r < half_rows; ++r) {
                        if (rowp[r] > 0.0f) pos_cands.push_back({rowp[r], vocab_offset + r});
                        else neg_cands.push_back({rowp[r], vocab_offset + r});
                    }
                    std::sort(pos_cands.begin(), pos_cands.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                    std::sort(neg_cands.begin(), neg_cands.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });

                    int32_t* hr = h_hist.data() + (size_t) t * kHistStride;
                    // Prefix [0..15] outside the tail 64 window: put top-1 token here to prove it is NOT penalized
                    // unless also present in [16..79].
                    if (!pos_cands.empty()) {
                        for (int i = 0; i < 16; ++i) hr[i] = pos_cands[0].second;
                    }
                    // Tail [16..79] (64 slots): mix top positive logits (with multiplicity 1..4), top negative logits,
                    // seam rows, +/-0.0f tie rows (5, 7), out-of-half ids, and -1/OOB sentinels.
                    int w = 16;
                    for (size_t i = 1; i < pos_cands.size() && w < 44; ++i) {
                        const int mult = (i <= 3) ? (int) (4 - i) : 1;
                        for (int m = 0; m < mult && w < 44; ++m) hr[w++] = pos_cands[i].second;
                    }
                    for (size_t i = 0; i < neg_cands.size() && w < 64; ++i) {
                        const int mult = (i < 2) ? 3 : 1;
                        for (int m = 0; m < mult && w < 64; ++m) hr[w++] = neg_cands[i].second;
                    }
                    if (w < 68 && half_rows > 7) {
                        hr[w++] = vocab_offset + 5;  // +0.0f row
                        hr[w++] = vocab_offset + 7;  // -0.0f row
                        hr[w++] = vocab_offset + 0;  // tie row 0
                        hr[w++] = vocab_offset + (half_rows - 1);  // odd tail row
                    }
                    if (w < 72 && vocab_offset > 10) {
                        hr[w++] = 3;                 // token in OTHER split half
                        hr[w++] = vocab_offset - 1;  // right below seam
                    }
                    if (w < 76) {
                        hr[w++] = -1;
                        hr[w++] = full_vocab + 5;    // OOB token id
                    }
                    for (; w < kHistStride; ++w) hr[w] = vocab_offset + ((w * 13 + t) % half_rows);

                    auto& rr = h_rows[(size_t) t];
                    rr.logits_row = t;
                    rr.out_idx = t;
                    rr.params.temperature = (t % 5 == 4) ? 0.0f : 0.7f;
                    rr.params.greedy = (rr.params.temperature <= 0.0f);
                    rr.params.top_k = 64;
                    const int mode = t % 5;
                    if (mode == 0) {
                        // Production Qwen4 config: presence_penalty=1.5, penalty_last_n=64
                        rr.params.penalty_last_n = 64;
                        rr.params.penalty_repeat = 1.0f;
                        rr.params.penalty_freq = 0.0f;
                        rr.params.penalty_present = 1.5f;
                    } else if (mode == 1) {
                        // All 3 combined: presence=1.5, frequency=0.5, repeat=1.15, last_n=64
                        rr.params.penalty_last_n = 64;
                        rr.params.penalty_repeat = 1.15f;
                        rr.params.penalty_freq = 0.5f;
                        rr.params.penalty_present = 1.5f;
                    } else if (mode == 2) {
                        // Pure repeat=1.15 (positive & negative logits) + shorter last_n=37
                        rr.params.penalty_last_n = 37;
                        rr.params.penalty_repeat = 1.15f;
                        rr.params.penalty_freq = 0.0f;
                        rr.params.penalty_present = 0.0f;
                    } else if (mode == 3) {
                        // Pure frequency=0.5, last_n=64
                        rr.params.penalty_last_n = 64;
                        rr.params.penalty_repeat = 1.0f;
                        rr.params.penalty_freq = 0.5f;
                        rr.params.penalty_present = 0.0f;
                    } else {
                        // Unpenalized greedy row mixed in the same batch!
                        rr.params.penalty_last_n = 0;
                        rr.params.penalty_repeat = 1.0f;
                        rr.params.penalty_freq = 0.0f;
                        rr.params.penalty_present = 0.0f;
                    }
                    if (rr.params.penalty_last_n > 0) {
                        rr.history = d_pen_hist + (size_t) t * kHistStride;
                        rr.history_len = kHistStride;
                        if (strata::kernels::pack_topk64_penalty_row(
                                hr, kHistStride, rr.params.penalty_last_n, rr.params.penalty_repeat,
                                rr.params.penalty_freq, rr.params.penalty_present, full_vocab,
                                h_tbl.rows[pen_row_off + t])) {
                            h_tbl.active_mask |= (1u << (pen_row_off + t));
                        }
                    }
                }

                CK(cudaMemcpy(d_pen_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * sizeof(strata::kernels::SamplerSlotRow),
                              cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_pen_tbl, &h_tbl, sizeof(h_tbl), cudaMemcpyHostToDevice));

                const size_t cur_elems = (size_t) T * (size_t) nb_half * 64u;
                CK(cudaMemsetAsync(d_cand_ref, 0x55, cur_elems * sizeof(int2), cs));
                CK(cudaMemsetAsync(d_cand_zd, 0xaa, cur_elems * sizeof(int2), cs));
                CK(cudaMemsetAsync(d_nf_zd, 0xff, (size_t) T * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t), cs));

                if (!strata::kernels::sample_dist_split_part_slots(d_ref_half, half_rows, vocab_offset, full_vocab,
                                                                   d_rows, T, 64, nb_half, d_cand_ref, cs)) {
                    std::fprintf(stderr, "FAIL %s pen T=%d half=%d: ref part_slots failed\n",
                                 type_label(type), T, half_rows);
                    return 1;
                }
                if (!strata::kernels::dense_i8_tc_bm64_topk64_mmvq(type, d_weights, d_xq, d_cand_zd, d_nf_zd,
                                                                   kNIn, half_rows, vocab_offset, T, 64, cs,
                                                                   full_vocab, d_pen_tbl, pen_row_off)) {
                    std::fprintf(stderr, "FAIL %s pen T=%d half=%d: dense_i8_tc_bm64_topk64_mmvq failed\n",
                                 type_label(type), T, half_rows);
                    return 1;
                }
                CK(cudaStreamSynchronize(cs));

                std::vector<int2> h_cref(cur_elems), h_czd(cur_elems);
                CK(cudaMemcpy(h_cref.data(), d_cand_ref, cur_elems * sizeof(int2), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_czd.data(), d_cand_zd, cur_elems * sizeof(int2), cudaMemcpyDeviceToHost));
                for (int t = 0; t < T; ++t) {
                    const int check_k = h_rows[(size_t) t].params.greedy ? 1 : 64;
                    for (int b = 0; b < nb_half; ++b) {
                        for (int r = 0; r < check_k; ++r) {
                            const size_t idx = ((size_t) t * (size_t) nb_half + (size_t) b) * 64u + (size_t) r;
                            if (h_cref[idx].x != h_czd[idx].x || h_cref[idx].y != h_czd[idx].y) {
                                std::fprintf(stderr,
                                             "FAIL %s penalty 0-ULP mismatch T=%d half=%d off=%d (t=%d blk=%d rank=%d): "
                                             "ref=(id=%d bits=0x%08x) zd=(id=%d bits=0x%08x)\n",
                                             type_label(type), T, half_rows, pen_row_off, t, b, r,
                                             h_cref[idx].x, (unsigned) h_cref[idx].y,
                                             h_czd[idx].x, (unsigned) h_czd[idx].y);
                                return 1;
                            }
                        }
                    }
                }
            }
        }
        cudaFree(d_pen_tbl);
        cudaFree(d_pen_hist);
    }

    // ---- Edge-case test: NaN, +Inf, -Inf handling + nf_half detection & auto-clear on next finite run ----
    {
        constexpr int kEdgeRows = 4113;  // 2 blocks (4096 + 17)
        constexpr int kEdgeT = 4;
        const int nb_edge = (kEdgeRows + strata::kernels::kDistSplitBlockSpan - 1) /
                            strata::kernels::kDistSplitBlockSpan;
        std::vector<uint8_t> h_poison = h_weights;
        // Block 0: inject NaN, +Inf (tie pair at 12 & 600), -Inf
        poison_row_scale(type, h_poison, kNIn, 3, 0x7e00u);     // NaN
        poison_row_scale(type, h_poison, kNIn, 12, 0x7c00u);    // +Inf (smaller id)
        poison_row_scale(type, h_poison, kNIn, 600, 0x7c00u);   // +Inf (larger id, across sub-block seam!)
        poison_row_scale(type, h_poison, kNIn, 700, 0xfc00u);   // -Inf (excluded from Top-64, still flags nf_half!)
        // Block 1 (all 17 rows = NaN -> tests all-sentinel block output!)
        for (int r = 4096; r < kEdgeRows; ++r) poison_row_scale(type, h_poison, kNIn, r, 0x7e00u);

        CK(cudaMemcpy(d_weights, h_poison.data(), h_poison.size(), cudaMemcpyHostToDevice));
        // Positive activations so +Inf stays +Inf and -Inf stays -Inf
        std::vector<float> h_pos_mixed((size_t) kEdgeT * kNIn, 0.25f);
        CK(cudaMemcpy(d_mixed, h_pos_mixed.data(), h_pos_mixed.size() * sizeof(float), cudaMemcpyHostToDevice));
        strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, kEdgeT, cs);

        if (!strata::kernels::dense_i8_tc_mmvq(type, d_weights, d_xq, d_ref_pad, kNIn, kPadRows, kEdgeT, cs)) {
            std::fprintf(stderr, "FAIL %s poison ref mmvq failed\n", type_label(type));
            return 1;
        }
        CK(cudaStreamSynchronize(cs));
        std::vector<float> h_pad((size_t) kEdgeT * kPadRows);
        CK(cudaMemcpy(h_pad.data(), d_ref_pad, h_pad.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> h_half((size_t) kEdgeT * kEdgeRows);
        for (int t = 0; t < kEdgeT; ++t) {
            std::memcpy(h_half.data() + (size_t) t * kEdgeRows, h_pad.data() + (size_t) t * kPadRows,
                        (size_t) kEdgeRows * sizeof(float));
        }
        CK(cudaMemcpy(d_ref_half, h_half.data(), h_half.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<strata::kernels::SamplerSlotRow> h_rows(kEdgeT);
        for (int t = 0; t < kEdgeT; ++t) {
            h_rows[(size_t) t].logits_row = t;
            h_rows[(size_t) t].out_idx = t;
            h_rows[(size_t) t].params.temperature = 0.7f;
            h_rows[(size_t) t].params.top_k = 64;
        }
        CK(cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * sizeof(strata::kernels::SamplerSlotRow),
                      cudaMemcpyHostToDevice));

        const int vocab_off = 5000;
        const int full_v = vocab_off + kEdgeRows;
        const size_t elems = (size_t) kEdgeT * (size_t) nb_edge * 64u;
        if (!strata::kernels::sample_dist_split_part_slots(d_ref_half, kEdgeRows, vocab_off, full_v,
                                                           d_rows, kEdgeT, 64, nb_edge, d_cand_ref, cs)) {
            std::fprintf(stderr, "FAIL %s poison ref part_slots failed\n", type_label(type));
            return 1;
        }
        strata::kernels::logits_nonfinite_rows(d_ref_half, kEdgeT, kEdgeRows, d_nf_ref, cs);
        if (!strata::kernels::dense_i8_tc_bm64_topk64_mmvq(type, d_weights, d_xq, d_cand_zd, d_nf_zd,
                                                           kNIn, kEdgeRows, vocab_off, kEdgeT, 64, cs, full_v)) {
            std::fprintf(stderr, "FAIL %s poison topk64_mmvq failed\n", type_label(type));
            return 1;
        }
        CK(cudaStreamSynchronize(cs));

        std::vector<int2> h_cref(elems), h_czd(elems);
        CK(cudaMemcpy(h_cref.data(), d_cand_ref, elems * sizeof(int2), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_czd.data(), d_cand_zd, elems * sizeof(int2), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < elems; ++i) {
            if (h_cref[i].x != h_czd[i].x || h_cref[i].y != h_czd[i].y) {
                std::fprintf(stderr, "FAIL %s NaN/Inf mismatch idx=%zu ref=(%d,0x%08x) zd=(%d,0x%08x)\n",
                             type_label(type), i, h_cref[i].x, (unsigned) h_cref[i].y,
                             h_czd[i].x, (unsigned) h_czd[i].y);
                return 1;
            }
        }
        // Verify +Inf ranked #0 (vocab_off + 12) and #1 (vocab_off + 600) in block 0, and block 1 all sentinels!
        if (h_czd[0].x != vocab_off + 12 || (uint32_t) h_czd[0].y != 0x7f800000u ||
            h_czd[1].x != vocab_off + 600 || (uint32_t) h_czd[1].y != 0x7f800000u ||
            h_czd[64].x != full_v || (uint32_t) h_czd[64].y != 0xff800000u) {
            std::fprintf(stderr, "FAIL %s unexpected +Inf/all-NaN rank ordering\n", type_label(type));
            return 1;
        }

        std::vector<uint32_t> h_nfz((size_t) kEdgeT * strata::kernels::kNonfiniteBlocks);
        CK(cudaMemcpy(h_nfz.data(), d_nf_zd, h_nfz.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < kEdgeT; ++t) {
            uint32_t any_bad = 0;
            for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b)
                any_bad |= h_nfz[(size_t) t * strata::kernels::kNonfiniteBlocks + b];
            if (any_bad == 0u) {
                std::fprintf(stderr, "FAIL %s poison row %d failed to set nf_half\n", type_label(type), t);
                return 1;
            }
        }

        // Now restore finite weights and re-run WITHOUT clearing d_nf_zd on host -> must auto-clear to 0!
        CK(cudaMemcpy(d_weights, h_weights.data(), h_weights.size(), cudaMemcpyHostToDevice));
        if (!strata::kernels::dense_i8_tc_bm64_topk64_mmvq(type, d_weights, d_xq, d_cand_zd, d_nf_zd,
                                                           kNIn, kEdgeRows, vocab_off, kEdgeT, 64, cs, full_v)) {
            std::fprintf(stderr, "FAIL %s clean re-run failed\n", type_label(type));
            return 1;
        }
        CK(cudaStreamSynchronize(cs));
        CK(cudaMemcpy(h_nfz.data(), d_nf_zd, h_nfz.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t w : h_nfz) {
            if (w != 0u) {
                std::fprintf(stderr, "FAIL %s clean re-run left stale nf_half=%u\n", type_label(type), w);
                return 1;
            }
        }
    }

    cudaFree(d_weights);
    cudaFree(d_mixed);
    cudaFree(d_xq);
    cudaFree(d_ref_pad);
    cudaFree(d_ref_half);
    cudaFree(d_cand_ref);
    cudaFree(d_cand_zd);
    cudaFree(d_nf_ref);
    cudaFree(d_nf_zd);
    cudaFree(d_rows);
    std::printf("PASS kernel 0-ULP + odd-tail + ties + NaN/Inf + penalties(pres/freq/rep,last_n<=64) (%s)\n",
                type_label(type));
    return 0;
}

int run_native_head_graph_parity_for_type(int type, cudaStream_t cs) {
    constexpr int kNIn = 2048;
    // Odd halves >= 16384: split_rows0 = 16385 (nb0=5), split_rows1 = 16385 (nb1=5), full = 32770
    constexpr int kNOut = 32770;
    const int max_t = std::min(16, (int) strata::kernels::kVerifyMaxT);
    const uint64_t w_bytes = strata::kernels::native_mmvq_weight_bytes(type, kNIn, kNOut);

    std::vector<uint8_t> h_weights;
    fill_weights(type, h_weights, kNIn, kNOut, type == 14 ? 0x3c6ef372u : 0xa54ff53au);

    // Cross-half tie right across the 16384 / 16385 split seam!
    const size_t rbytes = (size_t) (kNIn / 256) * block_bytes_of(type);
    std::memcpy(h_weights.data() + (size_t) 16385 * rbytes, h_weights.data() + (size_t) 16384 * rbytes, rbytes);

    strata::core::NativeHead split_head;
    if (!strata::core::NativeHeadSplitTestPeer::init_split(split_head, 0, 0, h_weights.data(), type, kNIn, kNOut,
                                                           w_bytes)) {
        std::fprintf(stderr, "FAIL %s: NativeHeadSplitTestPeer::init_split failed\n", type_label(type));
        return 1;
    }
    if (!split_head.supports_zero_dram_topk()) {
        std::fprintf(stderr, "FAIL %s: supports_zero_dram_topk() returned false\n", type_label(type));
        return 1;
    }
    if (!split_head.prepare_zero_dram_topk(max_t)) {
        std::fprintf(stderr, "FAIL %s: prepare_zero_dram_topk(%d) returned false\n", type_label(type), max_t);
        return 1;
    }

    void* d_ref_weights = nullptr;
    float *d_mixed = nullptr, *d_ref_logits = nullptr, *d_bias = nullptr;
    void *d_xq = nullptr, *d_xil = nullptr, *d_arg_scratch = nullptr;
    int32_t *d_ref_out = nullptr, *d_zd_out = nullptr, *d_graph_out = nullptr;
    int32_t *d_dtok = nullptr, *d_qbuf = nullptr, *d_hist = nullptr;
    uint32_t* d_split_nf = nullptr;
    int2 *d_ref_topk = nullptr, *d_zd_topk = nullptr;

    CK(cudaMalloc(&d_ref_weights, w_bytes));
    CK(cudaMemcpy(d_ref_weights, h_weights.data(), w_bytes, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**) &d_mixed, (size_t) max_t * kNIn * sizeof(float)));
    CK(cudaMalloc(&d_xq, (size_t) strata::kernels::native_q8_1_bytes(kNIn, max_t)));
    CK(cudaMalloc(&d_xil, (size_t) strata::kernels::native_q8_1_il_bytes(kNIn, std::max(4, max_t))));
    CK(cudaMalloc((void**) &d_ref_logits, (size_t) max_t * kNOut * sizeof(float)));
    CK(cudaMalloc((void**) &d_bias, (size_t) kNOut * sizeof(float)));
    CK(cudaMemset(d_bias, 0, (size_t) kNOut * sizeof(float)));
    CK(cudaMalloc(&d_arg_scratch, (size_t) strata::kernels::argmax_rows_scratch_bytes(max_t)));
    CK(cudaMemset(d_arg_scratch, 0, (size_t) strata::kernels::argmax_rows_scratch_bytes(max_t)));
    CK(cudaMalloc((void**) &d_ref_out, (size_t) max_t * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d_zd_out, (size_t) max_t * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d_graph_out, (size_t) max_t * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d_dtok, (size_t) max_t * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d_qbuf, (size_t) max_t * strata::core::kSpecQStride * sizeof(int32_t)));
    constexpr int kGraphHistStride = 80;
    CK(cudaMalloc((void**) &d_hist, (size_t) max_t * kGraphHistStride * sizeof(int32_t)));
    CK(cudaMemset(d_hist, 0, (size_t) max_t * kGraphHistStride * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d_split_nf, (size_t) max_t * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)));
    CK(cudaMalloc((void**) &d_ref_topk, (size_t) max_t * 64u * sizeof(int2)));
    CK(cudaMalloc((void**) &d_zd_topk, (size_t) max_t * 64u * sizeof(int2)));

    std::vector<float> h_mixed((size_t) max_t * kNIn);
    uint32_t rng = type == 14 ? 0x510e527fu : 0x9b05688cu;
    for (float& v : h_mixed) v = ((float) (xorshift32(rng) % 2001u) - 1000.0f) * 0.002f;
    CK(cudaMemcpy(d_mixed, h_mixed.data(), h_mixed.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int test_ts[] = {1, 4, 8, 12, 16};
    for (int T : test_ts) {
        if (T > max_t) continue;
        strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, T, cs);
        if (!strata::kernels::dense_i8_tc_mmvq(type, d_ref_weights, d_xq, d_ref_logits, kNIn, kNOut, T, cs)) {
            std::fprintf(stderr, "FAIL %s T=%d: ref full mmvq failed\n", type_label(type), T);
            return 1;
        }
        CK(cudaStreamSynchronize(cs));

        // Capture Zero-DRAM split head (head_logits_dev0 == nullptr!) into a CUDA Graph and replay 5x!
        CK(cudaMemsetAsync(d_graph_out, 0xff, (size_t) T * sizeof(int32_t), cs));
        CK(cudaMemsetAsync(d_split_nf, 0xff, (size_t) T * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t), cs));
        CK(cudaStreamSynchronize(cs));

        bool zd_used = false;
        CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        split_head.run_verify_split(d_xq, d_xil, /*head_logits_dev0=*/nullptr, 0, T, true, d_arg_scratch,
                                    d_graph_out, d_split_nf, cs, /*skip_argmax=*/true,
                                    /*zero_dram_topk=*/true, &zd_used);
        cudaGraph_t gr = nullptr;
        CK(cudaStreamEndCapture(cs, &gr));
        if (!zd_used) {
            cudaGraphDestroy(gr);
            std::fprintf(stderr, "FAIL %s T=%d: run_verify_split did not activate zero_dram_topk\n",
                         type_label(type), T);
            return 1;
        }
        cudaGraphExec_t exec = nullptr;
        CK(cudaGraphInstantiate(&exec, gr, 0));
        CK(cudaGraphDestroy(gr));
        CK(cudaGraphUpload(exec, cs));

        std::vector<float> h_ref_logits((size_t) T * kNOut);
        CK(cudaMemcpy(h_ref_logits.data(), d_ref_logits, h_ref_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Build base heterogeneous SamplerSlotRow batch (greedy + sampled, top_k in {0, 1, 20, 40, 64}, gumbel 0/1)
        std::vector<strata::kernels::SamplerSlotRow> base_rows((size_t) T);
        const int ks[] = {0, 1, 20, 40, 64};
        const float temps[] = {0.7f, 0.0f, 0.3f, 1.0f, 1.4f};
        const float top_ps[] = {0.95f, 1.0f, 0.75f, 0.9f};
        const float min_ps[] = {0.0f, 0.05f, 0.12f};
        for (int t = 0; t < T; ++t) {
            auto& r = base_rows[(size_t) t];
            r.logits_row = t;
            r.out_idx = t;
            r.params.seed = 9001ull + (uint64_t) t * 97ull;
            r.params.counter = 500ull + (uint64_t) t * 3ull;
            r.params.temperature = temps[(size_t) t % 5u];
            r.params.greedy = (r.params.temperature <= 0.0f);
            r.params.top_k = ks[(size_t) t % 5u];
            r.params.top_p = top_ps[(size_t) t % 4u];
            r.params.min_p = min_ps[(size_t) t % 3u];
            r.params.min_keep = 1 + (t % 3);
            r.params.gumbel = (t % 2 == 1);
        }

        // Precompute per-row top positive & negative token ids across BOTH halves for penalty stress.
        std::vector<std::vector<int>> row_top_pos((size_t) T), row_top_neg((size_t) T);
        for (int t = 0; t < T; ++t) {
            const float* lp = h_ref_logits.data() + (size_t) t * kNOut;
            std::vector<std::pair<float, int>> pc, nc;
            pc.reserve(kNOut);
            nc.reserve(kNOut);
            for (int v = 0; v < kNOut; ++v) {
                if (lp[v] > 0.0f) pc.push_back({lp[v], v});
                else nc.push_back({lp[v], v});
            }
            std::sort(pc.begin(), pc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::sort(nc.begin(), nc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (size_t i = 0; i < std::min<size_t>(pc.size(), 48u); ++i) row_top_pos[(size_t) t].push_back(pc[i].second);
            for (size_t i = 0; i < std::min<size_t>(nc.size(), 48u); ++i) row_top_neg[(size_t) t].push_back(nc[i].second);
        }

        // 5x CUDA Graph replays of the SAME captured exec with CHANGING penalty histories between replays!
        //   rep 0: no penalties
        //   rep 1: presence_penalty=1.5, penalty_last_n=64 (Qwen4 production config)
        //   rep 2: presence=1.5, frequency=0.5, repeat=1.15, penalty_last_n=64 (positive + negative logits + greedy)
        //   rep 3: rotating history + spec verification parity via stage_zero_dram_penalties_from_dev_hist
        //   rep 4: cleared back to no penalties (verifies active_mask resets cleanly to 0)
        std::vector<int2> rep0_topk((size_t) T * 64u);
        for (int rep = 0; rep < 5; ++rep) {
            auto rows = base_rows;
            std::vector<int32_t> h_hist((size_t) T * kGraphHistStride, -1);
            std::vector<strata::kernels::SamplerParams> stage_params((size_t) T);
            std::vector<const int32_t*> stage_ptrs((size_t) T, nullptr);
            std::vector<int> stage_lens((size_t) T, 0);

            if (rep == 0 || rep == 4) {
                if (!split_head.stage_zero_dram_penalties(nullptr, nullptr, nullptr, T, cs)) {
                    std::fprintf(stderr, "FAIL %s T=%d rep=%d: clear stage_zero_dram_penalties failed\n",
                                 type_label(type), T, rep);
                    return 1;
                }
            } else if (rep == 1 || rep == 2) {
                for (int t = 0; t < T; ++t) {
                    auto& r = rows[(size_t) t];
                    int32_t* hr = h_hist.data() + (size_t) t * kGraphHistStride;
                    // Put stale token in prefix [0..15] outside last_n=64 window.
                    if (!row_top_pos[(size_t) t].empty()) {
                        for (int i = 0; i < 16; ++i) hr[i] = row_top_pos[(size_t) t][0];
                    }
                    int w = 16;
                    const size_t start_i = (rep == 1) ? 0u : 1u;
                    for (size_t i = start_i; i < row_top_pos[(size_t) t].size() && w < 52; ++i) {
                        const int mult = (rep == 2 && i < 5) ? 3 : 1;
                        for (int m = 0; m < mult && w < 52; ++m) hr[w++] = row_top_pos[(size_t) t][i];
                    }
                    for (size_t i = 0; i < row_top_neg[(size_t) t].size() && w < 76; ++i) {
                        const int mult = (rep == 2 && i < 3) ? 2 : 1;
                        for (int m = 0; m < mult && w < 76; ++m) hr[w++] = row_top_neg[(size_t) t][i];
                    }
                    // Include cross-half seam tokens 16384 and 16385!
                    if (w < 80) hr[w++] = 16384;
                    if (w < 80) hr[w++] = 16385;
                    while (w < kGraphHistStride) hr[w++] = -1;

                    r.params.penalty_last_n = 64;
                    if (rep == 1) {
                        r.params.penalty_repeat = 1.0f;
                        r.params.penalty_freq = 0.0f;
                        r.params.penalty_present = 1.5f;
                    } else {
                        r.params.penalty_repeat = 1.15f;
                        r.params.penalty_freq = 0.5f;
                        r.params.penalty_present = 1.5f;
                    }
                    r.history = d_hist + (size_t) t * kGraphHistStride;
                    r.history_len = kGraphHistStride;
                    stage_params[(size_t) t] = r.params;
                    stage_ptrs[(size_t) t] = hr;
                    stage_lens[(size_t) t] = kGraphHistStride;
                }
                CK(cudaMemcpyAsync(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs));
                if (!split_head.stage_zero_dram_penalties(stage_params.data(), stage_ptrs.data(), stage_lens.data(),
                                                          T, cs)) {
                    std::fprintf(stderr, "FAIL %s T=%d rep=%d: stage_zero_dram_penalties failed\n",
                                 type_label(type), T, rep);
                    return 1;
                }
            } else {
                // rep == 3: uniform params with all 3 penalties staged via device history fallback!
                strata::kernels::SamplerParams usp{};
                usp.greedy = false;
                usp.temperature = 0.7f;
                usp.top_k = 40;
                usp.top_p = 0.95f;
                usp.min_p = 0.05f;
                usp.penalty_last_n = 64;
                usp.penalty_repeat = 1.15f;
                usp.penalty_freq = 0.5f;
                usp.penalty_present = 1.5f;
                usp.seed = 77777ull;
                usp.counter = 1234ull;
                for (int t = 0; t < T; ++t) {
                    int32_t* hr = h_hist.data() + (size_t) t * kGraphHistStride;
                    int w = 16;
                    for (size_t i = 0; i < row_top_pos[(size_t) t].size() && w < 56; ++i) {
                        const int mult = (i < 4) ? 2 : 1;
                        for (int m = 0; m < mult && w < 56; ++m) hr[w++] = row_top_pos[(size_t) t][i];
                    }
                    for (size_t i = 0; i < row_top_neg[(size_t) t].size() && w < 80; ++i) {
                        hr[w++] = row_top_neg[(size_t) t][i];
                    }
                    rows[(size_t) t].params = usp;
                    rows[(size_t) t].params.counter = usp.counter + (uint64_t) t;
                    rows[(size_t) t].history = d_hist + (size_t) t * kGraphHistStride;
                    rows[(size_t) t].history_len = kGraphHistStride;
                }
                CK(cudaMemcpyAsync(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs));
                if (!split_head.stage_zero_dram_penalties_from_dev_hist(usp, d_hist, kGraphHistStride, T, cs)) {
                    std::fprintf(stderr, "FAIL %s T=%d rep=3: stage_zero_dram_penalties_from_dev_hist failed\n",
                                 type_label(type), T);
                    return 1;
                }
            }

            CK(cudaGraphLaunch(exec, cs));

            if (!strata::kernels::sample_full_topk_slots_for_test(d_ref_logits, kNOut, rows.data(), T, 64,
                                                                  d_ref_out, d_ref_topk, cs)) {
                std::fprintf(stderr, "FAIL %s T=%d rep=%d: sample_full_topk_slots_for_test failed\n",
                             type_label(type), T, rep);
                return 1;
            }
            if (!split_head.sample_split_dist_topk_slots(/*head_logits_dev0=*/nullptr, T, rows.data(), T,
                                                         nullptr, nullptr, 0, d_zd_out, cs, d_zd_topk)) {
                std::fprintf(stderr, "FAIL %s T=%d rep=%d: sample_split_dist_topk_slots(nullptr) failed\n",
                             type_label(type), T, rep);
                return 1;
            }
            CK(cudaStreamSynchronize(cs));

            std::vector<int32_t> h_rout(T), h_zout(T);
            std::vector<int2> h_rtop((size_t) T * 64u), h_ztop((size_t) T * 64u);
            CK(cudaMemcpy(h_rout.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_zout.data(), d_zd_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_rtop.data(), d_ref_topk, h_rtop.size() * sizeof(int2), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_ztop.data(), d_zd_topk, h_ztop.size() * sizeof(int2), cudaMemcpyDeviceToHost));
            if (h_rout != h_zout) {
                std::fprintf(stderr, "FAIL %s T=%d rep=%d: sampled token mismatch after graph replay\n",
                             type_label(type), T, rep);
                return 1;
            }
            for (size_t i = 0; i < h_rtop.size(); ++i) {
                if (h_rtop[i].x != h_ztop[i].x || h_rtop[i].y != h_ztop[i].y) {
                    std::fprintf(stderr,
                                 "FAIL %s T=%d rep=%d: merged topk mismatch idx=%zu ref=(%d,0x%08x) zd=(%d,0x%08x)\n",
                                 type_label(type), T, rep, i, h_rtop[i].x, (unsigned) h_rtop[i].y,
                                 h_ztop[i].x, (unsigned) h_ztop[i].y);
                    return 1;
                }
            }
            if (rep == 0) rep0_topk = h_ztop;
            if (rep == 1 && std::memcmp(h_ztop.data(), rep0_topk.data(), h_ztop.size() * sizeof(int2)) == 0) {
                std::fprintf(stderr, "FAIL %s T=%d rep=1: presence_penalty=1.5 did not alter topk logits!\n",
                             type_label(type), T);
                return 1;
            }
            if (rep == 4 && std::memcmp(h_ztop.data(), rep0_topk.data(), h_ztop.size() * sizeof(int2)) != 0) {
                std::fprintf(stderr, "FAIL %s T=%d rep=4: clearing penalties did not restore rep=0 topk!\n",
                             type_label(type), T);
                return 1;
            }

            // On rep == 3 (T >= 4), also verify speculative rejection sampling WITH active penalties!
            if (rep == 3 && T >= 4) {
                const auto sp = rows[0].params;
                std::vector<int32_t> h_dtok(T);
                for (int t = 0; t < T - 1; ++t) h_dtok[t] = h_rtop[(size_t) t * 64u + (size_t) (t % 3)].x;
                std::vector<int32_t> h_q((size_t) T * strata::core::kSpecQStride, -1);
                for (int t = 0; t < T - 1; ++t) {
                    int32_t* qid = h_q.data() + (size_t) t * strata::core::kSpecQStride;
                    auto* qpr = reinterpret_cast<float*>(qid + strata::core::kSpecQEntries);
                    qid[0] = h_dtok[t];
                    qpr[0] = 0.6f;
                    qid[1] = h_rtop[(size_t) t * 64u + 3u].x;
                    qpr[1] = 0.4f;
                }
                CK(cudaMemcpy(d_dtok, h_dtok.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_qbuf, h_q.data(), h_q.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                if (!strata::kernels::sample_tokens_spec(d_ref_logits, T, kNOut, d_hist, kGraphHistStride, sp,
                                                         d_dtok, d_qbuf, T - 1, d_ref_out, cs)) {
                    std::fprintf(stderr, "FAIL %s T=%d rep=3: sample_tokens_spec(pen) failed\n", type_label(type), T);
                    return 1;
                }
                if (!split_head.sample_split_dist_topk_spec(/*head_logits_dev0=*/nullptr, T, d_hist, kGraphHistStride, sp,
                                                            d_dtok, d_qbuf, T - 1, false, d_zd_out, cs)) {
                    std::fprintf(stderr, "FAIL %s T=%d rep=3: sample_split_dist_topk_spec(nullptr, pen) failed\n",
                                 type_label(type), T);
                    return 1;
                }
                CK(cudaStreamSynchronize(cs));
                CK(cudaMemcpy(h_rout.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_zout.data(), d_zd_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (h_rout != h_zout) {
                    std::fprintf(stderr, "FAIL %s T=%d rep=3: penalized spec verification mismatch\n",
                                 type_label(type), T);
                    return 1;
                }
            }
        }
        CK(cudaGraphExecDestroy(exec));

        // Verify skip_argmax left d_graph_out == -1 and nf_half cleared to 0 after all 5 replays
        std::vector<int32_t> h_gout(T);
        CK(cudaMemcpy(h_gout.data(), d_graph_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            if (h_gout[t] != -1) {
                std::fprintf(stderr, "FAIL %s T=%d: skip_argmax touched m_out[%d]=%d\n", type_label(type), T, t, h_gout[t]);
                return 1;
            }
        }
        std::vector<uint32_t> h_nf((size_t) T * strata::kernels::kNonfiniteBlocks);
        CK(cudaMemcpy(h_nf.data(), d_split_nf, h_nf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t f : h_nf) {
            if (f != 0u) {
                std::fprintf(stderr, "FAIL %s T=%d: unexpected nonfinite flag %u after 5x graph replay\n",
                             type_label(type), T, f);
                return 1;
            }
        }

        // Negative safety guardrails: zero-DRAM nullptr path MUST refuse penalty_last_n > 64, unstaged penalties,
        // logit_bias != nullptr, and top_k > 64! (Note: rep == 4 cleared staged penalties above.)
        if (T == 4) {
            auto bad_pen65 = base_rows;
            bad_pen65[1].params.penalty_last_n = 65;
            bad_pen65[1].params.penalty_present = 1.5f;
            bad_pen65[1].history = d_hist;
            bad_pen65[1].history_len = kGraphHistStride;
            strata::kernels::SamplerParams bp[4] = {
                bad_pen65[0].params, bad_pen65[1].params, bad_pen65[2].params, bad_pen65[3].params};
            if (split_head.stage_zero_dram_penalties(bp, nullptr, nullptr, T, cs)) {
                std::fprintf(stderr, "FAIL %s: stage_zero_dram_penalties unexpectedly accepted penalty_last_n > 64\n",
                             type_label(type));
                return 1;
            }
            if (split_head.sample_split_dist_topk_slots(nullptr, T, bad_pen65.data(), T, nullptr, d_hist,
                                                        kGraphHistStride, d_zd_out, cs)) {
                std::fprintf(stderr, "FAIL %s: zero-DRAM path unexpectedly accepted penalty_last_n > 64\n",
                             type_label(type));
                return 1;
            }

            // Unstaged penalty (penalty_last_n=16 <= 64, but staged mask is 0 from rep 4!) MUST be rejected!
            auto unstaged_pen = base_rows;
            unstaged_pen[1].params.penalty_last_n = 16;
            unstaged_pen[1].params.penalty_repeat = 1.2f;
            unstaged_pen[1].history = d_hist;
            unstaged_pen[1].history_len = kGraphHistStride;
            if (split_head.sample_split_dist_topk_slots(nullptr, T, unstaged_pen.data(), T, nullptr, d_hist,
                                                        kGraphHistStride, d_zd_out, cs)) {
                std::fprintf(stderr, "FAIL %s: zero-DRAM path unexpectedly accepted unstaged penalty\n",
                             type_label(type));
                return 1;
            }

            auto bad_bias = base_rows;
            bad_bias[0].params.logit_bias = d_bias;
            if (split_head.sample_split_dist_topk_slots(nullptr, T, bad_bias.data(), T, nullptr, nullptr, 0, d_zd_out, cs)) {
                std::fprintf(stderr, "FAIL %s: zero-DRAM path unexpectedly accepted logit_bias != nullptr\n",
                             type_label(type));
                return 1;
            }

            auto bad_k = base_rows;
            bad_k[0].params.greedy = false;
            bad_k[0].params.temperature = 0.7f;
            bad_k[0].params.top_k = 100;
            if (split_head.sample_split_dist_topk_slots(nullptr, T, bad_k.data(), T, nullptr, nullptr, 0, d_zd_out, cs)) {
                std::fprintf(stderr, "FAIL %s: zero-DRAM path unexpectedly accepted top_k > 64\n",
                             type_label(type));
                return 1;
            }
        }
    }

    cudaFree(d_ref_weights);
    cudaFree(d_mixed);
    cudaFree(d_xq);
    cudaFree(d_xil);
    cudaFree(d_ref_logits);
    cudaFree(d_bias);
    cudaFree(d_arg_scratch);
    cudaFree(d_ref_out);
    cudaFree(d_zd_out);
    cudaFree(d_graph_out);
    cudaFree(d_dtok);
    cudaFree(d_qbuf);
    cudaFree(d_hist);
    cudaFree(d_split_nf);
    cudaFree(d_ref_topk);
    cudaFree(d_zd_topk);
    std::printf("PASS NativeHead CUDA-Graph 5x replay + 0-ULP dist-topk & spec + guardrails (%s)\n", type_label(type));
    return 0;
}

}  // namespace

int main() {
    // 0. Default opt-in gate MUST be 0 when unset.
    if (std::getenv("STRATA_SPLIT_HEAD_ZERO_DRAM") == nullptr &&
        strata::core::qwen4_split_head_zero_dram_enabled()) {
        std::fprintf(stderr, "FAIL STRATA_SPLIT_HEAD_ZERO_DRAM must default to 0\n");
        return 1;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "SKIP r5_zero_dram_top64_parity: no CUDA device\n");
        return 77;
    }
    CK(cudaSetDevice(0));

    // Enable BM64 reference paths before first dense_i8_tc call and enable STRATA_SPLIT_HEAD_ZERO_DRAM=1.
    set_env_var("STRATA_Q6K_BM64_DEC", "1");
    set_env_var("STRATA_SPLIT_HEAD_ZERO_DRAM", "1");
    strata::kernels::dense_i8_tc_set_qwen4_dec_bm64_ext(1);
    if (!strata::core::qwen4_split_head_zero_dram_enabled()) {
        std::fprintf(stderr, "FAIL STRATA_SPLIT_HEAD_ZERO_DRAM=1 did not activate\n");
        return 1;
    }

    cudaStream_t cs = nullptr;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    if (run_kernel_parity_for_type(14, cs) != 0) return 1;
    if (run_kernel_parity_for_type(13, cs) != 0) return 1;
    if (run_native_head_graph_parity_for_type(14, cs) != 0) return 1;
    if (run_native_head_graph_parity_for_type(13, cs) != 0) return 1;

    CK(cudaStreamDestroy(cs));
    std::printf("ALL PASS r5_zero_dram_top64_parity (Q6_K & Q5_K, T=1..16, odd-tail, ties/NaN/Inf, CUDA-Graph 5x)\n");
    return 0;
}
#else
int main() {
    std::fprintf(stderr, "SKIP r5_zero_dram_top64_parity: built without STRATA_Q4_OPT\n");
    return 77;
}
#endif
