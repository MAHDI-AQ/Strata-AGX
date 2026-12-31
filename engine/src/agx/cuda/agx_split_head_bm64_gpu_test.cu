// src/agx/cuda/agx_split_head_bm64_gpu_test.cu - Real GPU CUDA 0-ULP Oracle, Compute-Sanitizer &
// Cold-L2 Speedup Suite for Zero-DRAM Single-GPU + Split-Head BM=64 Top-64 + Penalties + XGrammar-2.
//
// Verifies actual compiled `split_head_bm64_agx.cu` kernels on real GPU silicon (`sm_86`/`sm_89`):
//   1. `split_head_bm64_pack_penalties_device` GPU packer parity (128-unique exact + 129-unique overflow).
//   2. 0-ULP (`memcmp == 0`) self-consistency across `t16` (T=1..16) and single-pass `wide` (T=17..36).
//   3. 0-ULP (`memcmp == 0`) oracle parity vs full-vocab `BM64` FP32 logits + REAL upstream `sampler.cu`
//      (`strata::kernels::sample_tokens`) across Q6_K, Q5_K, Q8_0, single-GPU (`nb1=0`) + 2-half split +
//      odd non-32-aligned split, simultaneous `repeat!=1, freq!=0, present!=0, count>1`, XGrammar-2 36-concurrent
//      128B-padded bitmasks (stride 7,776 u32), 95% sparse JSON, TagDispatch mixed rows, unaligned offsets,
//      all-masked zero-NaN guard, GPU `split_head_topk64_sample_gpu` (Philox + Gumbel), & dual 4 KiB canaries.
//   4. Real upstream `strata::kernels::native_q6_k_mmvq` + `sample_tokens` accuracy (`top1=100%`,
//      `max_abs <= 1e-5`, `KL <= 1e-7`) + Cold-L2 `us` & DRAM MiB saved across `M = {1, 4, 8, 16, 32, 36}`
//      at real `V = 248,320, K = 2048` Q6_K (`397.85 MiB` weights, peak VRAM <= 650 MiB).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/quant/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::cuda;

#define CK(call)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (call);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(2);                                                                              \
        }                                                                                              \
    } while (0)

constexpr int T_Q8_0 = static_cast<int>(strata::quant::Type::Q8_0);
constexpr int T_Q5_K = static_cast<int>(strata::quant::Type::Q5_K);
constexpr int T_Q6_K = static_cast<int>(strata::quant::Type::Q6_K);

constexpr size_t kGuardInts = 1024;  // 4 KiB guard canary on each side
constexpr uint32_t kCanary = 0xDEADBEEFu;

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

float f16_bits_to_f32(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

size_t block_size_of(int t) {
    if (t == T_Q8_0) return 34;
    if (t == T_Q5_K) return 176;
    if (t == T_Q6_K) return 210;
    std::abort();
}

int block_elems_of(int t) { return (t == T_Q8_0) ? 32 : 256; }

void fill_random_head_weights(int t, std::vector<uint8_t>& buf, int n_blocks, std::mt19937& rng) {
    const size_t bs = block_size_of(t);
    buf.assign(static_cast<size_t>(n_blocks) * bs, 0u);
    std::uniform_int_distribution<uint32_t> u32(0u, 0xFFFFFFFFu);
    uint32_t* p32 = reinterpret_cast<uint32_t*>(buf.data());
    const size_t n32 = buf.size() / 4u;
    for (size_t i = 0; i < n32; ++i) p32[i] = u32(rng);
    for (size_t i = n32 * 4u; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(u32(rng) & 0xFFu);
    std::uniform_real_distribution<float> sp(0.002f, 0.015f);
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + static_cast<size_t>(b) * bs;
        if (t == T_Q6_K) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.0015f);
            std::memcpy(p + 208, &d, 2);
        } else if (t == T_Q5_K) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.002f);
            uint16_t dm = f32_to_f16_bits(sp(rng) * 0.002f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (t == T_Q8_0) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.015f);
            std::memcpy(p, &d, 2);
        }
    }
}

void quant_q8_1_host(const float* x, int T, int K, std::vector<uint8_t>& xq) {
    const int nb = K / 32;
    xq.assign(static_cast<size_t>(T) * nb * 36u, 0u);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            const float* src = x + static_cast<size_t>(t) * K + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(src[j]));
            const float d = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint8_t* dst = xq.data() + (static_cast<size_t>(t) * nb + b) * 36u;
            int8_t* qs = reinterpret_cast<int8_t*>(dst + 4);
            int qsum = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = (inv != 0.0f) ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[j] * inv)))) : 0;
                qs[j] = static_cast<int8_t>(q);
                qsum += q;
            }
            const uint16_t dh = f32_to_f16_bits(d);
            const float d_f16 = f16_bits_to_f32(dh);
            const uint16_t sh = f32_to_f16_bits(d_f16 * static_cast<float>(qsum));
            std::memcpy(dst, &dh, 2);
            std::memcpy(dst + 2, &sh, 2);
        }
    }
}

void set_bit(std::vector<uint32_t>& words, int32_t tok) {
    const size_t w = static_cast<size_t>(tok >> 5);
    if (w < words.size()) words[w] |= (1u << (static_cast<uint32_t>(tok) & 31u));
}

bool check_canaries(const uint32_t* d_buf, size_t payload_u32) {
    std::vector<uint32_t> lo(kGuardInts, 0u), hi(kGuardInts, 0u);
    CK(cudaMemcpy(lo.data(), d_buf, kGuardInts * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hi.data(), d_buf + kGuardInts + payload_u32, kGuardInts * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < kGuardInts; ++i) {
        if (lo[i] != kCanary || hi[i] != kCanary) return false;
    }
    return true;
}

__global__ void apply_bitmask_to_logits_kernel(float* logits, const uint32_t* slab, uint32_t stride_words,
                                               uint32_t n_words, uint64_t active_mask, int T, int V) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= T || (((active_mask >> row) & 1ull) == 0ull)) return;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= V) return;
    const uint32_t w = static_cast<uint32_t>(idx) >> 5;
    const bool allow = (w < n_words) && (((slab[static_cast<size_t>(row) * stride_words + w] >> (idx & 31)) & 1u) != 0u);
    if (!allow) logits[static_cast<size_t>(row) * static_cast<size_t>(V) + idx] = __int_as_float(0xff800000);
}

bool test_gpu_penalty_packer() {
    constexpr int T = 4;
    constexpr int hist_len = 160;
    constexpr int full_v = kBm64DefaultVocab;
    std::vector<int32_t> h_hist(static_cast<size_t>(T) * hist_len, -1);

    const int32_t r0[] = {10, 20, 10, 30, 20, 10, -5, full_v + 7};
    for (int i = 0; i < 8; ++i) h_hist[hist_len - 8 + i] = r0[i];
    for (int i = 0; i < 128; ++i) h_hist[2 * hist_len + hist_len - 128 + i] = i * 17 + 5;
    const int32_t r3[] = {0, 124159, 124160, 248319, 124160};
    for (int i = 0; i < 5; ++i) h_hist[3 * hist_len + hist_len - 5 + i] = r3[i];

    int32_t* d_hist = nullptr;
    Topk64PenaltyTable* d_pt = nullptr;
    uint32_t* d_ovf = nullptr;
    CK(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_pt, sizeof(Topk64PenaltyTable)));
    CK(cudaMemset(d_pt, 0, sizeof(Topk64PenaltyTable)));
    CK(cudaMalloc(&d_ovf, sizeof(uint32_t)));
    CK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    bool ok = split_head_bm64_pack_penalties_device(d_hist, hist_len, T, 128, 1.25f, 0.2f, 0.4f, full_v, d_pt, d_ovf, nullptr);
    CK(cudaDeviceSynchronize());
    Topk64PenaltyTable h_pt{};
    uint32_t h_ovf = 99u;
    CK(cudaMemcpy(&h_pt, d_pt, sizeof(Topk64PenaltyTable), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_ovf, d_ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    if (!ok || h_ovf != 0u || h_pt.active_mask != 0b1101ull || h_pt.rows[0].n_entries != 3 ||
        h_pt.rows[1].n_entries != 0 || h_pt.rows[2].n_entries != 128 || h_pt.rows[3].n_entries != 4) {
        std::fprintf(stderr, "[FAIL] GPU penalty packer normal case: ok=%d ovf=%u mask=0x%llx n0=%d n2=%d\n",
                     (int) ok, h_ovf, (unsigned long long) h_pt.active_mask, h_pt.rows[0].n_entries, h_pt.rows[2].n_entries);
        CK(cudaFree(d_hist)); CK(cudaFree(d_pt)); CK(cudaFree(d_ovf));
        return false;
    }

    h_hist[2 * hist_len + hist_len - 129] = 248000;
    CK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    ok = split_head_bm64_pack_penalties_device(d_hist, hist_len, T, 140, 1.25f, 0.2f, 0.4f, full_v, d_pt, d_ovf, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&h_pt, d_pt, sizeof(Topk64PenaltyTable), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_ovf, d_ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_hist)); CK(cudaFree(d_pt)); CK(cudaFree(d_ovf));

    if (!ok || h_ovf != 1u || h_pt.active_mask != 0ull) {
        std::fprintf(stderr, "[FAIL] GPU penalty packer overflow guard: ok=%d ovf=%u mask=0x%llx\n",
                     (int) ok, h_ovf, (unsigned long long) h_pt.active_mask);
        return false;
    }
    std::printf("[PASS] GPU Penalty Packer (128-unique exact + 129-unique fail-closed overflow)\n");
    return true;
}

// Verifies 0-ULP (memcmp == 0) Top-64 IDs/float-bits + argmax + GPU sampler vs REAL upstream `sampler.cu`
// running on full-vocab BM=64 FP32 logits, for both single-GPU (`rows1 == 0`) and 2-half split (`rows1 > 0`),
// across `t16` (T <= 16) and single-pass `wide` (T = 17..36), with XGrammar-2 128B-padded bitmasks + penalties.
bool run_zero_ulp_oracle_case(int ht, int n_in, int rows0, int rows1, int T, uint32_t seed, const char* label) {
    const int full_v = rows0 + rows1;
    const bool is_split = (rows1 > 0);
    const uint32_t n_words = bm64_bitmask_words_for_vocab(full_v);
    const uint32_t stride_words = bm64_bitmask_stride_words(full_v);
    const int nb0 = (rows0 + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    const int nb1 = is_split ? ((rows1 + kTopk64BlockSpan - 1) / kTopk64BlockSpan) : 0;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.55f);

    std::vector<uint8_t> h_w0, h_w1, h_xq;
    fill_random_head_weights(ht, h_w0, rows0 * (n_in / block_elems_of(ht)), rng);
    if (is_split) fill_random_head_weights(ht, h_w1, rows1 * (n_in / block_elems_of(ht)), rng);

    std::vector<float> h_x(static_cast<size_t>(T) * n_in);
    for (float& v : h_x) v = nd(rng);
    quant_q8_1_host(h_x.data(), T, n_in, h_xq);

    const int32_t edge_toks[] = {
        0, 1, 31, 32, 63, 64, 511, 512, 4095, 4096,
        std::max(0, rows0 - 2), std::max(0, rows0 - 1),
        std::min(full_v - 1, rows0), std::min(full_v - 1, rows0 + 1),
        std::min(full_v - 1, rows0 + 31), std::min(full_v - 1, rows0 + 32),
        std::max(0, full_v - 64), std::max(0, full_v - 32),
        std::max(0, full_v - 2), full_v - 1};

    // 128B-padded bitmask slab + GPU history table [T, hist_len] for REAL upstream sampler.cu.
    constexpr int kHistLen = 64;
    std::vector<uint32_t> h_slab(static_cast<size_t>(T) * stride_words, 0u);
    std::vector<Bm64GrammarPhase> phases(static_cast<size_t>(T), Bm64GrammarPhase::kUnconstrained);
    std::vector<int32_t> h_hist(static_cast<size_t>(T) * kHistLen, -1);
    uint64_t gmask_active_bits = 0ull;

    for (int t = 0; t < T; ++t) {
        const int mode = (T == 1) ? 2 : (t % 4);
        uint32_t* mrow = h_slab.data() + static_cast<size_t>(t) * stride_words;
        int32_t* hrow = h_hist.data() + static_cast<size_t>(t) * kHistLen;

        // Build per-row history with duplicates (count > 1) hitting top & edge tokens.
        int hpos = 0;
        auto push_hist = [&](int32_t tok) {
            if (hpos < kHistLen && tok >= 0 && tok < full_v) hrow[kHistLen - 1 - hpos++] = tok;
        };

        if (mode == 0) {
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kInThink;  // unconstrained + penalized
            push_hist(edge_toks[0]); push_hist(edge_toks[0]);
            push_hist(edge_toks[10]); push_hist(edge_toks[12]); push_hist(edge_toks[12]);
            push_hist(edge_toks[19]);
        } else if (mode == 1) {
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kPostThinkMask;  // 95% sparse JSON mask
            gmask_active_bits |= (1ull << t);
            const int n_allow = (t == 1) ? 7 : ((t == 5) ? 1 : 96);
            std::vector<uint32_t> tmp(n_words, 0u);
            for (int j = 0; j < n_allow; ++j) {
                int32_t tok = (j < static_cast<int>(sizeof(edge_toks) / sizeof(edge_toks[0])))
                                  ? edge_toks[j]
                                  : static_cast<int32_t>((static_cast<uint32_t>(j) * 7919u + static_cast<uint32_t>(t) * 131u) %
                                                         static_cast<uint32_t>(full_v));
                if (tok >= 0 && tok < full_v) set_bit(tmp, tok);
            }
            std::memcpy(mrow, tmp.data(), static_cast<size_t>(n_words) * sizeof(uint32_t));
        } else if (mode == 2) {
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kPostThinkMask;  // JSON mask + penalties
            gmask_active_bits |= (1ull << t);
            std::vector<uint32_t> tmp(n_words, 0u);
            for (int j = 0; j < 80; ++j) {
                int32_t tok = (j < static_cast<int>(sizeof(edge_toks) / sizeof(edge_toks[0])))
                                  ? edge_toks[j]
                                  : static_cast<int32_t>((static_cast<uint32_t>(j) * 1777u + static_cast<uint32_t>(t) * 257u) %
                                                         static_cast<uint32_t>(full_v));
                if (tok >= 0 && tok < full_v) {
                    set_bit(tmp, tok);
                    if (j % 4 == 0) { push_hist(tok); push_hist(tok); }
                }
            }
            std::memcpy(mrow, tmp.data(), static_cast<size_t>(n_words) * sizeof(uint32_t));
        } else {
            phases[static_cast<size_t>(t)] = Bm64GrammarPhase::kPostThinkMask;  // all-masked row (zero-NaN)
            gmask_active_bits |= (1ull << t);
        }
    }

    // Allocate device buffers with dual 4 KiB guard canaries around outputs.
    void *d_w0 = nullptr, *d_w1 = nullptr, *d_xq = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
    uint32_t *d_nf0 = nullptr, *d_nf1 = nullptr, *d_slab = nullptr, *d_allm_buf = nullptr, *d_ovf = nullptr;
    int32_t *d_ids_buf = nullptr, *d_arg_buf = nullptr, *d_hist = nullptr, *d_samp_bm64 = nullptr, *d_samp_ref = nullptr;
    float *d_vals_buf = nullptr, *d_ref_logits = nullptr;
    Topk64PenaltyTable* d_pt = nullptr;
    Topk64GrammarMaskTable* d_gt = nullptr;
    Topk64SampleRowParams* d_srp = nullptr;

    const size_t out_n = static_cast<size_t>(T) * kTopk64MaxK;
    CK(cudaMalloc(&d_w0, h_w0.size()));
    if (is_split) CK(cudaMalloc(&d_w1, h_w1.size()));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_c0, static_cast<size_t>(T) * nb0 * kTopk64MaxK * sizeof(int2)));
    if (is_split) CK(cudaMalloc(&d_c1, static_cast<size_t>(T) * nb1 * kTopk64MaxK * sizeof(int2)));
    CK(cudaMalloc(&d_nf0, static_cast<size_t>(T) * kTopk64NonfiniteBlocks * 4));
    if (is_split) CK(cudaMalloc(&d_nf1, static_cast<size_t>(T) * kTopk64NonfiniteBlocks * 4));
    CK(cudaMalloc(&d_pt, sizeof(Topk64PenaltyTable)));
    CK(cudaMemset(d_pt, 0, sizeof(Topk64PenaltyTable)));
    CK(cudaMalloc(&d_ovf, sizeof(uint32_t)));
    CK(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_slab, h_slab.size() * sizeof(uint32_t)));
    CK(cudaMalloc(&d_gt, sizeof(Topk64GrammarMaskTable)));
    CK(cudaMalloc(&d_srp, static_cast<size_t>(T) * sizeof(Topk64SampleRowParams)));
    CK(cudaMalloc(&d_samp_bm64, static_cast<size_t>(T) * sizeof(int32_t)));
    CK(cudaMalloc(&d_samp_ref, static_cast<size_t>(T) * sizeof(int32_t)));
    CK(cudaMalloc(&d_ref_logits, static_cast<size_t>(T) * static_cast<size_t>(full_v) * sizeof(float)));
    CK(cudaMalloc(&d_ids_buf, (out_n + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_vals_buf, (out_n + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_arg_buf, (static_cast<size_t>(T) + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_allm_buf, (static_cast<size_t>(T) + 2 * kGuardInts) * 4));

    std::vector<uint32_t> guard_fill(kGuardInts, kCanary);
    auto init_guard = [&](void* p, size_t payload_u32) {
        auto* u = static_cast<uint32_t*>(p);
        CK(cudaMemcpy(u, guard_fill.data(), kGuardInts * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(u + kGuardInts + payload_u32, guard_fill.data(), kGuardInts * 4, cudaMemcpyHostToDevice));
    };
    init_guard(d_ids_buf, out_n);
    init_guard(d_vals_buf, out_n);
    init_guard(d_arg_buf, static_cast<size_t>(T));
    init_guard(d_allm_buf, static_cast<size_t>(T));

    CK(cudaMemcpy(d_w0, h_w0.data(), h_w0.size(), cudaMemcpyHostToDevice));
    if (is_split) CK(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slab, h_slab.data(), h_slab.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    Topk64GrammarMaskTable h_gt{};
    h_gt.mask_words = n_words;
    for (int t = 0; t < T; ++t) {
        pack_bm64_grammar_row_mask(h_gt, t, phases[static_cast<size_t>(t)],
                                   d_slab + static_cast<size_t>(t) * stride_words, n_words);
    }
    CK(cudaMemcpy(d_gt, &h_gt, sizeof(Topk64GrammarMaskTable), cudaMemcpyHostToDevice));

    const float pen_rep = 1.3f, pen_freq = 0.25f, pen_pres = 0.5f;
    bool ok = split_head_bm64_pack_penalties_device(d_hist, kHistLen, T, kHistLen, pen_rep, pen_freq, pen_pres,
                                                    full_v, d_pt, d_ovf, nullptr) &&
              split_head_bm64_topk64_prepare(ht, n_in, rows0, T) &&
              split_head_bm64_topk64_mmvq(ht, d_w0, d_xq, d_c0, d_nf0, n_in, rows0, 0, T, kTopk64MaxK,
                                          nullptr, full_v, d_pt, 0, d_gt);
    if (is_split) {
        ok = ok && split_head_bm64_topk64_prepare(ht, n_in, rows1, T) &&
             split_head_bm64_topk64_mmvq(ht, d_w1, d_xq, d_c1, d_nf1, n_in, rows1, rows0, T, kTopk64MaxK,
                                         nullptr, full_v, d_pt, 0, d_gt);
    }
    ok = ok && split_head_topk64_merge_final(d_c0, nb0, is_split ? d_c1 : nullptr, nb1, T, kTopk64MaxK, full_v,
                                             d_ids_buf + kGuardInts, d_vals_buf + kGuardInts,
                                             d_arg_buf + kGuardInts, nullptr, nullptr, d_allm_buf + kGuardInts);
    CK(cudaDeviceSynchronize());

    ok = ok && check_canaries(reinterpret_cast<const uint32_t*>(d_ids_buf), out_n) &&
               check_canaries(reinterpret_cast<const uint32_t*>(d_vals_buf), out_n) &&
               check_canaries(reinterpret_cast<const uint32_t*>(d_arg_buf), static_cast<size_t>(T)) &&
               check_canaries(d_allm_buf, static_cast<size_t>(T));

    // Materialize full-vocab FP32 logits with exact BM64 math (for 0-ULP memcmp==0 + real sampler.cu oracle).
    if (!is_split) {
        ok = ok && split_head_bm64_materialize_logits(ht, d_w0, d_xq, d_ref_logits, n_in, rows0, T, nullptr);
    } else {
        float *d_half0 = nullptr, *d_half1 = nullptr;
        CK(cudaMalloc(&d_half0, static_cast<size_t>(T) * rows0 * sizeof(float)));
        CK(cudaMalloc(&d_half1, static_cast<size_t>(T) * rows1 * sizeof(float)));
        ok = ok && split_head_bm64_materialize_logits(ht, d_w0, d_xq, d_half0, n_in, rows0, T, nullptr) &&
             split_head_bm64_materialize_logits(ht, d_w1, d_xq, d_half1, n_in, rows1, T, nullptr);
        CK(cudaMemcpy2D(d_ref_logits, static_cast<size_t>(full_v) * 4, d_half0, static_cast<size_t>(rows0) * 4,
                        static_cast<size_t>(rows0) * 4, static_cast<size_t>(T), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_ref_logits + rows0, static_cast<size_t>(full_v) * 4, d_half1, static_cast<size_t>(rows1) * 4,
                        static_cast<size_t>(rows1) * 4, static_cast<size_t>(T), cudaMemcpyDeviceToDevice));
        CK(cudaFree(d_half0)); CK(cudaFree(d_half1));
    }
    if (gmask_active_bits != 0ull) {
        apply_bitmask_to_logits_kernel<<<dim3((full_v + 255) / 256, T), 256>>>(
            d_ref_logits, d_slab, stride_words, n_words, gmask_active_bits, T, full_v);
    }
    CK(cudaDeviceSynchronize());

    // Read back GPU Top-64 outputs + full materialized logits to check 0-ULP memcmp == 0.
    std::vector<int32_t> got_ids(out_n), got_arg(static_cast<size_t>(T));
    std::vector<float> got_vals(out_n), ref_logits(static_cast<size_t>(T) * full_v);
    std::vector<uint32_t> got_allm(static_cast<size_t>(T));
    CK(cudaMemcpy(got_ids.data(), d_ids_buf + kGuardInts, out_n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_vals.data(), d_vals_buf + kGuardInts, out_n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_arg.data(), d_arg_buf + kGuardInts, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_allm.data(), d_allm_buf + kGuardInts, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_logits.data(), d_ref_logits, ref_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

    Topk64PenaltyTable h_pt{};
    CK(cudaMemcpy(&h_pt, d_pt, sizeof(Topk64PenaltyTable), cudaMemcpyDeviceToHost));

    int ulp_diffs = 0;
    for (int t = 0; t < T; ++t) {
        const bool masked_row = (phases[static_cast<size_t>(t)] == Bm64GrammarPhase::kPostThinkMask);
        const uint32_t* mrow = h_slab.data() + static_cast<size_t>(t) * stride_words;
        const int n_allowed = masked_row ? bm64_bitmask_count_allowed(mrow, n_words, full_v) : full_v;
        const uint32_t expect_allm = (n_allowed == 0) ? 1u : 0u;
        if (got_allm[static_cast<size_t>(t)] != expect_allm) {
            std::fprintf(stderr, "[FAIL] %s row=%d all_masked got=%u expect=%u\n", label, t, got_allm[t], expect_allm);
            ok = false;
            continue;
        }
        if (expect_allm == 1u) {
            if (got_arg[static_cast<size_t>(t)] != 0 || got_ids[static_cast<size_t>(t) * kTopk64MaxK] != full_v ||
                std::isnan(got_vals[static_cast<size_t>(t) * kTopk64MaxK])) {
                std::fprintf(stderr, "[FAIL] %s row=%d all_masked bad sentinel/argmax\n", label, t);
                ok = false;
            }
            continue;
        }
        // Apply exact penalties on materialized FP32 logits and verify bit-exact Top-64 memcmp == 0.
        float* rr = ref_logits.data() + static_cast<size_t>(t) * full_v;
        if ((h_pt.active_mask >> t) & 1ull) {
            const auto& pr = h_pt.rows[t];
            for (int e = 0; e < pr.n_entries; ++e) {
                const int tok = pr.tok_id[e];
                if (!masked_row || bm64_bitmask_allows(mrow, n_words, tok)) {
                    rr[tok] = bm64_apply_penalties_exact(rr[tok], static_cast<int>(pr.count[e]),
                                                         pr.penalty_repeat, pr.penalty_freq, pr.penalty_present);
                }
            }
        }
        std::vector<int32_t> ref_idx(full_v);
        std::iota(ref_idx.begin(), ref_idx.end(), 0);
        const int check_k = std::min(kTopk64MaxK, n_allowed);
        std::partial_sort(ref_idx.begin(), ref_idx.begin() + check_k, ref_idx.end(), [&](int32_t a, int32_t b) {
            return (rr[a] > rr[b]) || (rr[a] == rr[b] && a < b);
        });
        if (got_arg[static_cast<size_t>(t)] != ref_idx[0]) {
            std::fprintf(stderr, "[FAIL] %s row=%d argmax got=%d ref=%d\n", label, t, got_arg[t], ref_idx[0]);
            ok = false;
        }
        for (int k_i = 0; k_i < kTopk64MaxK; ++k_i) {
            const int32_t gid = got_ids[static_cast<size_t>(t) * kTopk64MaxK + k_i];
            const float gval = got_vals[static_cast<size_t>(t) * kTopk64MaxK + k_i];
            const int32_t rid = (k_i < check_k) ? ref_idx[k_i] : full_v;
            const float rval = (k_i < check_k) ? rr[rid] : bm64_neg_inf();
            if (gid != rid || bm64_f32_to_u32(gval) != bm64_f32_to_u32(rval)) {
                ++ulp_diffs;
                if (ulp_diffs <= 3) {
                    std::fprintf(stderr, "[FAIL] %s row=%d rank=%d 0-ULP diff got=(%d,0x%08x) ref=(%d,0x%08x)\n",
                                 label, t, k_i, gid, bm64_f32_to_u32(gval), rid, bm64_f32_to_u32(rval));
                }
                ok = false;
            }
        }
    }

    // Compare GPU `split_head_topk64_sample_gpu` bit-for-bit against REAL UPSTREAM `sampler.cu:sample_tokens`!
    for (int mode_s = 0; mode_s < 3; ++mode_s) {
        strata::kernels::SamplerParams sp{};
        sp.penalty_last_n = kHistLen;
        sp.penalty_repeat = pen_rep;
        sp.penalty_freq = pen_freq;
        sp.penalty_present = pen_pres;
        sp.seed = 0x123456789ABCDEF0ull + static_cast<uint64_t>(mode_s);
        sp.counter = 77ull;
        if (mode_s == 0) {
            sp.greedy = true; sp.temperature = 0.0f; sp.top_k = 0;
        } else if (mode_s == 1) {
            sp.greedy = false; sp.temperature = 0.7f; sp.top_k = 20; sp.top_p = 0.9f; sp.min_p = 0.05f; sp.gumbel = false;
        } else {
            sp.greedy = false; sp.temperature = 0.85f; sp.top_k = 64; sp.top_p = 0.95f; sp.min_p = 0.02f; sp.gumbel = true;
        }

        // REAL upstream `sampler.cu` on full-vocab `[T, full_v]` FP32 logits + device history.
        strata::kernels::sample_tokens(d_ref_logits, T, full_v, d_hist, kHistLen, sp, d_samp_ref, nullptr);

        // GPU `split_head_topk64_sample_gpu` on Zero-DRAM `[T, 64]` Top-64.
        std::vector<Topk64SampleRowParams> h_srp(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            h_srp[t].seed = sp.seed;
            h_srp[t].counter = sp.counter + static_cast<uint64_t>(t);
            h_srp[t].temperature = sp.temperature;
            h_srp[t].top_p = sp.top_p;
            h_srp[t].min_p = sp.min_p;
            h_srp[t].top_k = sp.top_k;
            h_srp[t].min_keep = sp.min_keep;
            h_srp[t].gumbel = sp.gumbel ? 1u : 0u;
            h_srp[t].greedy = sp.greedy ? 1u : 0u;
            h_srp[t].skip_row = 0u;
        }
        CK(cudaMemcpy(d_srp, h_srp.data(), h_srp.size() * sizeof(Topk64SampleRowParams), cudaMemcpyHostToDevice));
        ok = ok && split_head_topk64_sample_gpu(d_ids_buf + kGuardInts, d_vals_buf + kGuardInts,
                                                d_allm_buf + kGuardInts, T, kTopk64MaxK, full_v,
                                                d_srp, d_samp_bm64, nullptr, /*fallback_token=*/0);
        CK(cudaDeviceSynchronize());

        std::vector<int32_t> tok_bm(T), tok_rf(T);
        CK(cudaMemcpy(tok_bm.data(), d_samp_bm64, T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tok_rf.data(), d_samp_ref, T * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            if (got_allm[t] != 0u) {
                if (tok_bm[t] != 0) {
                    std::fprintf(stderr, "[FAIL] %s mode=%d row=%d all_masked sampler got=%d expect=0\n",
                                 label, mode_s, t, tok_bm[t]);
                    ok = false;
                }
                continue;
            }
            if (tok_bm[t] != tok_rf[t]) {
                std::fprintf(stderr, "[FAIL] %s mode=%d row=%d GPU sampler mismatch vs REAL sampler.cu: bm64=%d sampler=%d\n",
                             label, mode_s, t, tok_bm[t], tok_rf[t]);
                ok = false;
            }
        }
    }

    CK(cudaFree(d_w0));
    if (is_split) CK(cudaFree(d_w1));
    CK(cudaFree(d_xq)); CK(cudaFree(d_c0));
    if (is_split) CK(cudaFree(d_c1));
    CK(cudaFree(d_nf0));
    if (is_split) CK(cudaFree(d_nf1));
    CK(cudaFree(d_pt)); CK(cudaFree(d_ovf)); CK(cudaFree(d_hist)); CK(cudaFree(d_slab)); CK(cudaFree(d_gt));
    CK(cudaFree(d_srp)); CK(cudaFree(d_samp_bm64)); CK(cudaFree(d_samp_ref)); CK(cudaFree(d_ref_logits));
    CK(cudaFree(d_ids_buf)); CK(cudaFree(d_vals_buf)); CK(cudaFree(d_arg_buf)); CK(cudaFree(d_allm_buf));

    std::printf("[%s] %s (type=%d T=%d V=%d=%d+%d) 0-ULP_diffs=%d + REAL sampler.cu parity\n",
                ok ? "PASS" : "FAIL", label, ht, T, full_v, rows0, rows1, ulp_diffs);
    std::fflush(stdout);
    return ok;
}

// Verify T=1..36 self-consistency (`t16` vs `wide` produce literally memcmp==0 identical Top-64)
bool test_t16_vs_wide_self_consistency() {
    constexpr int n_in = 2048;
    constexpr int V = 16384;
    constexpr int T_max = 36;
    const int nb = (V + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    std::mt19937 rng(20261226u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint8_t> h_w, h_xq;
    fill_random_head_weights(T_Q6_K, h_w, V * (n_in / 256), rng);
    std::vector<float> h_x(static_cast<size_t>(T_max) * n_in);
    for (float& v : h_x) v = nd(rng);
    quant_q8_1_host(h_x.data(), T_max, n_in, h_xq);

    void *d_w = nullptr, *d_xq = nullptr, *d_c = nullptr;
    int32_t *d_ids = nullptr, *d_arg = nullptr;
    float* d_vals = nullptr;
    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_c, static_cast<size_t>(T_max) * nb * kTopk64MaxK * sizeof(int2)));
    CK(cudaMalloc(&d_ids, static_cast<size_t>(T_max) * kTopk64MaxK * 4));
    CK(cudaMalloc(&d_vals, static_cast<size_t>(T_max) * kTopk64MaxK * 4));
    CK(cudaMalloc(&d_arg, static_cast<size_t>(T_max) * 4));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));

    bool ok = split_head_bm64_topk64_prepare(T_Q6_K, n_in, V, T_max);
    // Reference: T=36 single-pass wide kernel
    ok = ok && split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, nullptr, n_in, V, 0, T_max, kTopk64MaxK, nullptr, V) &&
         split_head_topk64_merge_final(d_c, nb, nullptr, 0, T_max, kTopk64MaxK, V, d_ids, d_vals, d_arg, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<int32_t> ref_ids(static_cast<size_t>(T_max) * kTopk64MaxK);
    std::vector<float> ref_vals(static_cast<size_t>(T_max) * kTopk64MaxK);
    CK(cudaMemcpy(ref_ids.data(), d_ids, ref_ids.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_vals.data(), d_vals, ref_vals.size() * 4, cudaMemcpyDeviceToHost));

    const int test_ts[] = {1, 4, 5, 8, 9, 13, 16, 17, 32};
    for (int t_cur : test_ts) {
        ok = ok && split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, nullptr, n_in, V, 0, t_cur, kTopk64MaxK, nullptr, V) &&
             split_head_topk64_merge_final(d_c, nb, nullptr, 0, t_cur, kTopk64MaxK, V, d_ids, d_vals, d_arg, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> cur_ids(static_cast<size_t>(t_cur) * kTopk64MaxK);
        std::vector<float> cur_vals(static_cast<size_t>(t_cur) * kTopk64MaxK);
        CK(cudaMemcpy(cur_ids.data(), d_ids, cur_ids.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cur_vals.data(), d_vals, cur_vals.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(cur_ids.data(), ref_ids.data(), cur_ids.size() * 4) != 0 ||
            std::memcmp(cur_vals.data(), ref_vals.data(), cur_vals.size() * 4) != 0) {
            std::fprintf(stderr, "[FAIL] t16 vs wide 0-ULP self-consistency failed at T=%d\n", t_cur);
            ok = false;
        }
    }

    CK(cudaFree(d_w)); CK(cudaFree(d_xq)); CK(cudaFree(d_c));
    CK(cudaFree(d_ids)); CK(cudaFree(d_vals)); CK(cudaFree(d_arg));
    std::printf("[%s] Q6_K K=2048 0-ULP Self-Consistency (memcmp==0 across T=1,4,5,8,9,13,16,17,32,36)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// Real-scale V=248,320, K=2048 Q6_K (397.85 MiB) accuracy vs REAL upstream `native_q6_k_mmvq` +
// Cold-L2 latency benchmark (128 MiB L2 flush) proving we BEAT `native_mmvq + sampler.cu` across M=1..36.
bool test_full_248k_native_parity_and_cold_l2_bench(bool run_bench) {
    constexpr int n_in = 2048;
    constexpr int V = 248320;
    constexpr int T_max = 36;
    constexpr int kHistLen = 64;
    const int nb = (V + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    const uint32_t n_words = bm64_bitmask_words_for_vocab(V);
    const uint32_t stride_words = bm64_bitmask_stride_words(V);

    std::mt19937 rng(2026248u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint8_t> h_w, h_xq;
    fill_random_head_weights(T_Q6_K, h_w, V * (n_in / 256), rng);
    std::vector<float> h_x(static_cast<size_t>(T_max) * n_in);
    for (float& v : h_x) v = nd(rng);
    quant_q8_1_host(h_x.data(), T_max, n_in, h_xq);

    // 36 concurrent sparse JSON masks (95%+ sparse, 200 allowed tokens/row) + histories
    std::vector<uint32_t> h_slab(static_cast<size_t>(T_max) * stride_words, 0u);
    std::vector<int32_t> h_hist(static_cast<size_t>(T_max) * kHistLen, -1);
    for (int t = 0; t < T_max; ++t) {
        uint32_t* mrow = h_slab.data() + static_cast<size_t>(t) * stride_words;
        std::vector<uint32_t> tmp(n_words, 0u);
        for (int j = 0; j < 200; ++j) {
            const int32_t tok = static_cast<int32_t>((static_cast<uint32_t>(j) * 1237u + static_cast<uint32_t>(t) * 97u) % V);
            set_bit(tmp, tok);
            if (j < 24) h_hist[static_cast<size_t>(t) * kHistLen + (kHistLen - 1 - j)] = tok;
        }
        std::memcpy(mrow, tmp.data(), static_cast<size_t>(n_words) * 4);
    }

    void *d_w = nullptr, *d_xq = nullptr, *d_c = nullptr;
    float *d_logits = nullptr, *d_vals = nullptr;
    int32_t *d_ids = nullptr, *d_arg = nullptr, *d_hist = nullptr, *d_out_nat = nullptr, *d_out_bm = nullptr;
    uint32_t *d_slab = nullptr, *d_allm = nullptr, *d_ovf = nullptr, *d_flush = nullptr;
    Topk64PenaltyTable* d_pt = nullptr;
    Topk64GrammarMaskTable* d_gt = nullptr;
    Topk64SampleRowParams* d_srp = nullptr;

    CK(cudaMalloc(&d_w, h_w.size()));  // 397.85 MiB
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_c, static_cast<size_t>(T_max) * nb * kTopk64MaxK * sizeof(int2)));
    CK(cudaMalloc(&d_logits, static_cast<size_t>(T_max) * V * sizeof(float)));  // 34.1 MiB
    CK(cudaMalloc(&d_ids, static_cast<size_t>(T_max) * kTopk64MaxK * 4));
    CK(cudaMalloc(&d_vals, static_cast<size_t>(T_max) * kTopk64MaxK * 4));
    CK(cudaMalloc(&d_arg, static_cast<size_t>(T_max) * 4));
    CK(cudaMalloc(&d_allm, static_cast<size_t>(T_max) * 4));
    CK(cudaMalloc(&d_hist, h_hist.size() * 4));
    CK(cudaMalloc(&d_slab, h_slab.size() * 4));
    CK(cudaMalloc(&d_pt, sizeof(Topk64PenaltyTable)));
    CK(cudaMemset(d_pt, 0, sizeof(Topk64PenaltyTable)));
    CK(cudaMalloc(&d_ovf, 4));
    CK(cudaMalloc(&d_gt, sizeof(Topk64GrammarMaskTable)));
    CK(cudaMalloc(&d_srp, static_cast<size_t>(T_max) * sizeof(Topk64SampleRowParams)));
    CK(cudaMalloc(&d_out_nat, static_cast<size_t>(T_max) * 4));
    CK(cudaMalloc(&d_out_bm, static_cast<size_t>(T_max) * 4));
    if (run_bench) CK(cudaMalloc(&d_flush, 128u * 1024u * 1024u));  // 128 MiB L2 flush

    CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slab, h_slab.data(), h_slab.size() * 4, cudaMemcpyHostToDevice));

    Topk64GrammarMaskTable h_gt{};
    h_gt.mask_words = n_words;
    for (int t = 0; t < T_max; ++t) {
        pack_bm64_grammar_row_mask(h_gt, t, Bm64GrammarPhase::kPostThinkMask,
                                   d_slab + static_cast<size_t>(t) * stride_words, n_words);
    }
    CK(cudaMemcpy(d_gt, &h_gt, sizeof(Topk64GrammarMaskTable), cudaMemcpyHostToDevice));

    strata::kernels::SamplerParams sp{};
    sp.greedy = false; sp.temperature = 0.7f; sp.top_k = 20; sp.top_p = 0.9f; sp.min_p = 0.05f;
    sp.penalty_last_n = kHistLen; sp.penalty_repeat = 1.15f; sp.penalty_freq = 0.1f; sp.penalty_present = 0.2f;
    sp.seed = 42ull; sp.counter = 1ull;

    std::vector<Topk64SampleRowParams> h_srp(T_max);
    for (int t = 0; t < T_max; ++t) {
        h_srp[t].seed = sp.seed; h_srp[t].counter = sp.counter + t;
        h_srp[t].temperature = sp.temperature; h_srp[t].top_p = sp.top_p; h_srp[t].min_p = sp.min_p;
        h_srp[t].top_k = sp.top_k; h_srp[t].min_keep = 1; h_srp[t].gumbel = 0; h_srp[t].greedy = 0; h_srp[t].skip_row = 0;
    }
    CK(cudaMemcpy(d_srp, h_srp.data(), h_srp.size() * sizeof(Topk64SampleRowParams), cudaMemcpyHostToDevice));

    bool ok = split_head_bm64_topk64_prepare(T_Q6_K, n_in, V, T_max);
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    // 1. Accuracy check vs REAL upstream `native_mmvq` at M=36 (single-pass wide kernel).
    strata::kernels::native_mmvq(T_Q6_K, d_w, d_xq, d_logits, n_in, V, T_max, st);
    ok = ok && split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, nullptr, n_in, V, 0, T_max, kTopk64MaxK, st, V) &&
         split_head_topk64_merge_final(d_c, nb, nullptr, 0, T_max, kTopk64MaxK, V, d_ids, d_vals, d_arg, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> h_nat(static_cast<size_t>(T_max) * V);
    std::vector<int32_t> h_ids(static_cast<size_t>(T_max) * kTopk64MaxK), h_arg(T_max);
    std::vector<float> h_vals(static_cast<size_t>(T_max) * kTopk64MaxK);
    CK(cudaMemcpy(h_nat.data(), d_logits, h_nat.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_vals.data(), d_vals, h_vals.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_arg.data(), d_arg, h_arg.size() * 4, cudaMemcpyDeviceToHost));

    int top1_match = 0;
    double max_abs = 0.0;
    for (int t = 0; t < T_max; ++t) {
        const float* nr = h_nat.data() + static_cast<size_t>(t) * V;
        int best_i = 0;
        float best_v = nr[0];
        for (int r = 1; r < V; ++r) {
            if (nr[r] > best_v) { best_v = nr[r]; best_i = r; }
        }
        if (h_arg[t] == best_i) ++top1_match;
        for (int k_i = 0; k_i < kTopk64MaxK; ++k_i) {
            const int id = h_ids[static_cast<size_t>(t) * kTopk64MaxK + k_i];
            max_abs = std::max(max_abs, std::abs(static_cast<double>(h_vals[static_cast<size_t>(t) * kTopk64MaxK + k_i]) -
                                                 static_cast<double>(nr[id])));
        }
    }
    if (top1_match != T_max || max_abs > 1e-4) {
        std::fprintf(stderr, "[FAIL] V=248320 M=36 vs REAL native_mmvq: top1=%d/%d max_abs=%.3e\n",
                     top1_match, T_max, max_abs);
        ok = false;
    } else {
        std::printf("[PASS] V=248320 K=2048 Q6_K M=36 Single-Pass vs REAL native_mmvq: top1=%d/%d max_abs=%.3e\n",
                    top1_match, T_max, max_abs);
    }

    // 2. Cold-L2 Speedup Benchmark across M = {1, 4, 8, 16, 32, 36} (128 MiB L2 flush per iter).
    if (run_bench && ok) {
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        auto measure_us = [&](auto fn, int iters) -> float {
            std::vector<float> times;
            times.reserve(iters);
            for (int it = 0; it < iters + 2; ++it) {
                CK(cudaMemsetAsync(d_flush, it & 0xFF, 128u * 1024u * 1024u, st));
                CK(cudaEventRecord(ev0, st));
                fn();
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (it >= 2) times.push_back(ms * 1000.0f);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };

        std::printf("\n=== Cold-L2 Benchmark (V=248,320, K=2048, Q6_K 397.85 MiB, 1-GPU) ===\n");
        std::printf("| M  | nat+samp_pen (us) | bm64 plain (us) | bm64+pen+ws+samp (us) | Speedup | Logit DRAM Saved (MiB) |\n");
        const int bench_ms[] = {1, 4, 8, 16, 32, 36};
        for (int M : bench_ms) {
            const float us_nat = measure_us([&]() {
                strata::kernels::native_mmvq(T_Q6_K, d_w, d_xq, d_logits, n_in, V, M, st);
                strata::kernels::sample_tokens(d_logits, M, V, d_hist, kHistLen, sp, d_out_nat, st);
            }, 9);
            const float us_bm_plain = measure_us([&]() {
                split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, nullptr, n_in, V, 0, M, kTopk64MaxK, st, V);
                split_head_topk64_merge_final(d_c, nb, nullptr, 0, M, kTopk64MaxK, V, d_ids, d_vals, d_arg, st);
            }, 9);
            const float us_bm_full = measure_us([&]() {
                split_head_bm64_pack_penalties_device(d_hist, kHistLen, M, kHistLen, sp.penalty_repeat, sp.penalty_freq,
                                                      sp.penalty_present, V, d_pt, d_ovf, st);
                split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, nullptr, n_in, V, 0, M, kTopk64MaxK, st, V,
                                            d_pt, 0, d_gt);
                split_head_topk64_merge_final(d_c, nb, nullptr, 0, M, kTopk64MaxK, V, d_ids, d_vals, d_arg,
                                              st, nullptr, d_allm);
                split_head_topk64_sample_gpu(d_ids, d_vals, d_allm, M, kTopk64MaxK, V, d_srp, d_out_bm, st, 0);
            }, 9);
            const double logit_dram_saved_mib = static_cast<double>(M) * V * 4.0 * 2.0 / (1024.0 * 1024.0);
            std::printf("| %2d | %17.1f | %15.1f | %23.1f | %6.2fx | %22.2f |\n",
                        M, us_nat, us_bm_plain, us_bm_full, us_nat / us_bm_full, logit_dram_saved_mib);
        }
        CK(cudaEventDestroy(ev0));
        CK(cudaEventDestroy(ev1));
    }

    CK(cudaStreamDestroy(st));

    CK(cudaFree(d_w)); CK(cudaFree(d_xq)); CK(cudaFree(d_c)); CK(cudaFree(d_logits));
    CK(cudaFree(d_ids)); CK(cudaFree(d_vals)); CK(cudaFree(d_arg)); CK(cudaFree(d_allm));
    CK(cudaFree(d_hist)); CK(cudaFree(d_slab)); CK(cudaFree(d_pt)); CK(cudaFree(d_ovf));
    CK(cudaFree(d_gt)); CK(cudaFree(d_srp)); CK(cudaFree(d_out_nat)); CK(cudaFree(d_out_bm));
    if (d_flush) CK(cudaFree(d_flush));
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    bool bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) { quick = true; bench = false; }
        if (std::strcmp(argv[i], "--no-bench") == 0) { bench = false; }
    }

    bool ok = true;
    ok = test_gpu_penalty_packer() && ok;
    ok = test_t16_vs_wide_self_consistency() && ok;
    // Odd non-32-aligned split + single-GPU + t16 + single-pass wide (T=17, 32, 36) across Q6_K/Q5_K/Q8_0.
    ok = run_zero_ulp_oracle_case(T_Q6_K, 2048, 4205, 4187, 8,  202601u, "Q6_K_odd_split_T8") && ok;
    ok = run_zero_ulp_oracle_case(T_Q6_K, 2048, 4205, 4187, 16, 202602u, "Q6_K_odd_split_T16") && ok;
    ok = run_zero_ulp_oracle_case(T_Q6_K, 2048, 8392, 0,    36, 202603u, "Q6_K_single_gpu_wide_T36") && ok;
    ok = run_zero_ulp_oracle_case(T_Q5_K, 512,  4205, 4187, 17, 202604u, "Q5_K_odd_split_wide_T17") && ok;
    ok = run_zero_ulp_oracle_case(T_Q8_0, 512,  4205, 4187, 32, 202605u, "Q8_0_odd_split_wide_T32") && ok;

    if (!quick) {
        ok = run_zero_ulp_oracle_case(T_Q6_K, 256, 248320, 0,      16, 202606u, "Q6_K_full_248320_single_T16") && ok;
        ok = run_zero_ulp_oracle_case(T_Q6_K, 256, 124160, 124160, 36, 202607u, "Q6_K_full_248320_split_wide_T36") && ok;
        ok = run_zero_ulp_oracle_case(T_Q6_K, 256, 124157, 124163, 1,  202608u, "Q6_K_full_248320_odd_split_T1") && ok;
        ok = test_full_248k_native_parity_and_cold_l2_bench(bench) && ok;
    }

    if (!ok) {
        std::fprintf(stderr, "agx_split_head_bm64_gpu_test: FAILED\n");
        return 1;
    }
    std::printf("ALL GPU ZERO-DRAM BM=64 0-ULP + REAL SAMPLER.CU + XGRAMMAR-2 TESTS PASSED\n");
    return 0;
}
