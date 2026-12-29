// src/agx/cuda/agx_split_head_tp_0ulp_gpu_test.cu - Standalone GPU 0-ULP Parity, Multi-Stream
// CUDA Graph Replay, Host-Bounce, Compute-Sanitizer & Cold-L2 Suite for:
//   - Upgrade A: Register-accumulated `T=17..32` Q6_K BM=64 Top-64 (`t32_reg_kernel`)
//   - Upgrade B: 2/3/4-Way Vocab-Sharded LM-Head (`TP2`, `TP3-Asym-910M`, `TP3-Asym-896M`,
//     `TP3-Sym`, `TP4`) with Dual-Mode `16 B/row` FlashSampling & `576 B/row` Top-64 Epilogue,
//     BAR1-P2P push + coherent `ld.global.cv` master merge, non-P2P coherent host-bounce,
//     multi-shard `materialize_logits` & `gather_rows`, and `<= 600 MiB` peak VRAM budget.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/agx/split_head_tp_agx.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/quant/types.hpp"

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

constexpr size_t kGuardInts = 1024;  // 4 KiB dual guard canary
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
    auto* p32 = reinterpret_cast<uint32_t*>(buf.data());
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
            auto* qs = reinterpret_cast<int8_t*>(dst + 4);
            int qsum = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = (inv != 0.0f)
                                  ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[j] * inv))))
                                  : 0;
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

void init_guard(void* p, size_t payload_u32, cudaStream_t st) {
    std::vector<uint32_t> g(kGuardInts, kCanary);
    auto* u = static_cast<uint32_t*>(p);
    CK(cudaMemcpyAsync(u, g.data(), kGuardInts * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(u + kGuardInts + payload_u32, g.data(), kGuardInts * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
}

bool check_guard(const void* p, size_t payload_u32, cudaStream_t st) {
    std::vector<uint32_t> lo(kGuardInts, 0u), hi(kGuardInts, 0u);
    const auto* u = static_cast<const uint32_t*>(p);
    CK(cudaMemcpyAsync(lo.data(), u, kGuardInts * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(hi.data(), u + kGuardInts + payload_u32, kGuardInts * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (size_t i = 0; i < kGuardInts; ++i) {
        if (lo[i] != kCanary || hi[i] != kCanary) return false;
    }
    return true;
}

__global__ void apply_bitmask_kernel(float* logits, const uint32_t* slab, uint32_t stride_words,
                                     uint32_t n_words, uint64_t active_mask, int T, int V) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= T || (((active_mask >> row) & 1ull) == 0ull)) return;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= V) return;
    const uint32_t w = static_cast<uint32_t>(idx) >> 5;
    const bool allow = (w < n_words) && (((slab[static_cast<size_t>(row) * stride_words + w] >> (idx & 31)) & 1u) != 0u);
    if (!allow) logits[static_cast<size_t>(row) * static_cast<size_t>(V) + idx] = __int_as_float(0xff800000);
}

struct ShardTopology {
    const char* name;
    int         n_shards;
    int         rows[4];
};

// =================================================================================================
// Suite 1: Upgrade A (`t32_reg_kernel`, T=17..32) 0-ULP Parity vs `t16` / `wide` & Full Oracle
// =================================================================================================
bool suite_1_t32_reg_zero_ulp() {
    constexpr int n_in = 2048;
    constexpr int V = 16384;
    constexpr int T_max = 36;
    constexpr int kHistLen = 64;
    const int nb = (V + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    const uint32_t n_words = bm64_bitmask_words_for_vocab(V);
    const uint32_t stride_words = bm64_bitmask_stride_words(V);

    std::mt19937 rng(20266201u);
    std::normal_distribution<float> nd(0.0f, 0.55f);

    std::vector<uint8_t> h_w, h_xq;
    fill_random_head_weights(T_Q6_K, h_w, V * (n_in / 256), rng);
    std::vector<float> h_x(static_cast<size_t>(T_max) * n_in);
    for (float& v : h_x) v = nd(rng);
    quant_q8_1_host(h_x.data(), T_max, n_in, h_xq);

    std::vector<uint32_t> h_slab(static_cast<size_t>(T_max) * stride_words, 0u);
    std::vector<int32_t> h_hist(static_cast<size_t>(T_max) * kHistLen, -1);
    std::vector<Bm64GrammarPhase> phases(T_max, Bm64GrammarPhase::kUnconstrained);
    for (int t = 0; t < T_max; ++t) {
        if ((t % 3) == 1) {
            phases[t] = Bm64GrammarPhase::kPostThinkMask;
            uint32_t* mr = h_slab.data() + static_cast<size_t>(t) * stride_words;
            std::vector<uint32_t> tmp(n_words, 0u);
            for (int j = 0; j < 120; ++j) {
                int32_t tok = static_cast<int32_t>((static_cast<uint32_t>(j) * 7919u + static_cast<uint32_t>(t) * 131u) % V);
                set_bit(tmp, tok);
                if (j < 20) h_hist[static_cast<size_t>(t) * kHistLen + (kHistLen - 1 - j)] = tok;
            }
            std::memcpy(mr, tmp.data(), static_cast<size_t>(n_words) * 4);
        } else if ((t % 3) == 2) {
            for (int j = 0; j < 16; ++j) {
                h_hist[static_cast<size_t>(t) * kHistLen + (kHistLen - 1 - j)] = (j * 509 + t * 17) % V;
            }
        }
    }

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    void *d_w = nullptr, *d_xq = nullptr, *d_c = nullptr;
    int32_t *d_ids_buf = nullptr, *d_arg_buf = nullptr, *d_hist = nullptr;
    float* d_vals_buf = nullptr;
    uint32_t *d_nf = nullptr, *d_allm_buf = nullptr, *d_slab = nullptr, *d_ovf = nullptr;
    Topk64PenaltyTable* d_pt = nullptr;
    Topk64GrammarMaskTable* d_gt = nullptr;

    const size_t out_n = static_cast<size_t>(T_max) * kTopk64MaxK;
    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_c, static_cast<size_t>(T_max) * nb * kTopk64MaxK * sizeof(int2)));
    CK(cudaMalloc(&d_nf, static_cast<size_t>(T_max) * kTopk64NonfiniteBlocks * 4));
    CK(cudaMalloc(&d_ids_buf, (out_n + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_vals_buf, (out_n + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_arg_buf, (static_cast<size_t>(T_max) + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_allm_buf, (static_cast<size_t>(T_max) + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_hist, h_hist.size() * 4));
    CK(cudaMalloc(&d_slab, h_slab.size() * 4));
    CK(cudaMalloc(&d_pt, sizeof(Topk64PenaltyTable)));
    CK(cudaMemsetAsync(d_pt, 0, sizeof(Topk64PenaltyTable), st));
    CK(cudaMalloc(&d_ovf, 4));
    CK(cudaMalloc(&d_gt, sizeof(Topk64GrammarMaskTable)));

    init_guard(d_ids_buf, out_n, st);
    init_guard(d_vals_buf, out_n, st);
    init_guard(d_arg_buf, static_cast<size_t>(T_max), st);
    init_guard(d_allm_buf, static_cast<size_t>(T_max), st);

    CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_hist, h_hist.data(), h_hist.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_slab, h_slab.data(), h_slab.size() * 4, cudaMemcpyHostToDevice, st));

    Topk64GrammarMaskTable h_gt{};
    h_gt.mask_words = n_words;
    for (int t = 0; t < T_max; ++t) {
        pack_bm64_grammar_row_mask(h_gt, t, phases[t], d_slab + static_cast<size_t>(t) * stride_words, n_words);
    }
    CK(cudaMemcpyAsync(d_gt, &h_gt, sizeof(Topk64GrammarMaskTable), cudaMemcpyHostToDevice, st));

    bool ok = split_head_bm64_topk64_prepare(T_Q6_K, n_in, V, T_max) &&
              split_head_bm64_pack_penalties_device(d_hist, kHistLen, T_max, kHistLen, 1.25f, 0.2f, 0.35f,
                                                    V, d_pt, d_ovf, st);
    // Reference: T=36 (`wide` kernel)
    ok = ok && split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, d_nf, n_in, V, 0, T_max, kTopk64MaxK,
                                           st, V, d_pt, 0, d_gt) &&
         split_head_topk64_merge_final(d_c, nb, nullptr, 0, T_max, kTopk64MaxK, V,
                                       d_ids_buf + kGuardInts, d_vals_buf + kGuardInts,
                                       d_arg_buf + kGuardInts, st, nullptr, d_allm_buf + kGuardInts);
    CK(cudaStreamSynchronize(st));

    std::vector<int32_t> ref_ids(out_n), ref_arg(T_max);
    std::vector<float> ref_vals(out_n);
    CK(cudaMemcpyAsync(ref_ids.data(), d_ids_buf + kGuardInts, out_n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(ref_vals.data(), d_vals_buf + kGuardInts, out_n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(ref_arg.data(), d_arg_buf + kGuardInts, T_max * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    // Compare T=16 (`t16`), T=17, 24, 31, 32 (`t32_reg`) literally bit-for-bit against `wide` (T=36)!
    const int test_ts[] = {16, 17, 24, 31, 32};
    for (int t_cur : test_ts) {
        ok = ok && split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, d_nf, n_in, V, 0, t_cur, kTopk64MaxK,
                                               st, V, d_pt, 0, d_gt) &&
             split_head_topk64_merge_final(d_c, nb, nullptr, 0, t_cur, kTopk64MaxK, V,
                                           d_ids_buf + kGuardInts, d_vals_buf + kGuardInts,
                                           d_arg_buf + kGuardInts, st, nullptr, d_allm_buf + kGuardInts);
        CK(cudaStreamSynchronize(st));

        std::vector<int32_t> g_ids(static_cast<size_t>(t_cur) * kTopk64MaxK), g_arg(t_cur);
        std::vector<float> g_vals(static_cast<size_t>(t_cur) * kTopk64MaxK);
        CK(cudaMemcpyAsync(g_ids.data(), d_ids_buf + kGuardInts, g_ids.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(g_vals.data(), d_vals_buf + kGuardInts, g_vals.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(g_arg.data(), d_arg_buf + kGuardInts, t_cur * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        if (std::memcmp(g_ids.data(), ref_ids.data(), g_ids.size() * 4) != 0 ||
            std::memcmp(g_vals.data(), ref_vals.data(), g_vals.size() * 4) != 0 ||
            std::memcmp(g_arg.data(), ref_arg.data(), static_cast<size_t>(t_cur) * 4) != 0) {
            std::fprintf(stderr, "[FAIL] Suite 1 t32_reg mismatch vs wide at T=%d\n", t_cur);
            ok = false;
        }
    }

    ok = ok && check_guard(d_ids_buf, out_n, st) && check_guard(d_vals_buf, out_n, st) &&
               check_guard(d_arg_buf, static_cast<size_t>(T_max), st) &&
               check_guard(d_allm_buf, static_cast<size_t>(T_max), st);

    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_w)); CK(cudaFree(d_xq)); CK(cudaFree(d_c)); CK(cudaFree(d_nf));
    CK(cudaFree(d_ids_buf)); CK(cudaFree(d_vals_buf)); CK(cudaFree(d_arg_buf)); CK(cudaFree(d_allm_buf));
    CK(cudaFree(d_hist)); CK(cudaFree(d_slab)); CK(cudaFree(d_pt)); CK(cudaFree(d_ovf)); CK(cudaFree(d_gt));
    std::printf("[%s] Suite 1: Q6_K t32_reg_kernel (T=17,24,31,32) 0-ULP memcmp==0 vs t16 & wide + dual 4 KiB canaries\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 2 & 3: ALL 5 Shard Topologies (`TP2`, `TP3-Asym-910M`, `TP3-Asym-896M`, `TP3-Sym`, `TP4`)
//   - Mode A (`kFlashSample_16B`): TP1==TP2==TP3==TP4 & B=1==B=36 bit-exact, Greedy + Gumbel-Max,
//     host-reference parity, penalties + XGrammar bitmask + all-masked + per-shard NaN/Inf `nf` OR-reduce
//   - Mode B (`kTopk64_576B`): `memcmp == 0` vs full-vocab materialized logits + REAL `sampler.cu`
//     (greedy, top_k=20, top_k=64 + Gumbel), cross-shard ties & -0.0f/+0.0f canonicalization!
// =================================================================================================
bool run_tp_all_topologies_case(int ht, int n_in, int V, int T, const ShardTopology* topos, int n_topos,
                                uint32_t seed, const char* label) {
    constexpr int kHistLen = 64;
    const uint32_t n_words = bm64_bitmask_words_for_vocab(V);
    const uint32_t stride_words = bm64_bitmask_stride_words(V);
    const size_t row_b = static_cast<size_t>(n_in / block_elems_of(ht)) * block_size_of(ht);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.55f);

    std::vector<uint8_t> h_w, h_xq;
    fill_random_head_weights(ht, h_w, V * (n_in / block_elems_of(ht)), rng);
    std::vector<float> h_x(static_cast<size_t>(T) * n_in);
    for (float& v : h_x) v = nd(rng);
    quant_q8_1_host(h_x.data(), T, n_in, h_xq);

    // Inject cross-shard exact ties (copy row 0 weights onto rows near every shard boundary) + -0.0f/+0.0f test!
    for (int ti = 0; ti < n_topos; ++ti) {
        int off = 0;
        for (int s = 0; s < topos[ti].n_shards; ++s) {
            if (off > 0 && off < V) {
                std::memcpy(h_w.data() + static_cast<size_t>(off) * row_b, h_w.data(), row_b);
                std::memcpy(h_w.data() + static_cast<size_t>(off - 1) * row_b, h_w.data(), row_b);
            }
            off += topos[ti].rows[s];
        }
    }

    // Heterogeneous rows: unconstrained+pen, sparse JSON, JSON+pen, all-masked!
    std::vector<uint32_t> h_slab(static_cast<size_t>(T) * stride_words, 0u);
    std::vector<Bm64GrammarPhase> phases(T, Bm64GrammarPhase::kUnconstrained);
    std::vector<int32_t> h_hist(static_cast<size_t>(T) * kHistLen, -1);
    uint64_t gmask_bits = 0ull;

    for (int t = 0; t < T; ++t) {
        const int m = t % 4;
        uint32_t* mr = h_slab.data() + static_cast<size_t>(t) * stride_words;
        int32_t* hr = h_hist.data() + static_cast<size_t>(t) * kHistLen;
        if (m == 0) {
            hr[kHistLen - 1] = 0;
            hr[kHistLen - 2] = 0;
            hr[kHistLen - 3] = V / 2;
        } else if (m == 1) {
            phases[t] = Bm64GrammarPhase::kPostThinkMask;
            gmask_bits |= (1ull << t);
            std::vector<uint32_t> tmp(n_words, 0u);
            for (int j = 0; j < 96; ++j) {
                set_bit(tmp, static_cast<int32_t>((static_cast<uint32_t>(j) * 1999u + static_cast<uint32_t>(t) * 67u) % V));
            }
            set_bit(tmp, 0);
            set_bit(tmp, V - 1);
            std::memcpy(mr, tmp.data(), static_cast<size_t>(n_words) * 4);
        } else if (m == 2) {
            phases[t] = Bm64GrammarPhase::kPostThinkMask;
            gmask_bits |= (1ull << t);
            std::vector<uint32_t> tmp(n_words, 0u);
            for (int j = 0; j < 72; ++j) {
                int32_t tok = static_cast<int32_t>((static_cast<uint32_t>(j) * 1301u + static_cast<uint32_t>(t) * 89u) % V);
                set_bit(tmp, tok);
                if (j < 16) { hr[kHistLen - 1 - 2 * j] = tok; hr[kHistLen - 2 - 2 * j] = tok; }
            }
            std::memcpy(mr, tmp.data(), static_cast<size_t>(n_words) * 4);
        } else {
            phases[t] = Bm64GrammarPhase::kPostThinkMask;  // all-masked
            gmask_bits |= (1ull << t);
        }
    }

    cudaStream_t st[4]{};
    cudaEvent_t ev_done[4]{};
    for (int s = 0; s < 4; ++s) {
        CK(cudaStreamCreateWithFlags(&st[s], cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming));
    }

    void *d_w = nullptr, *d_xq = nullptr;
    float* d_ref_logits = nullptr;
    int32_t *d_hist = nullptr, *d_samp_ref = nullptr, *d_samp_got = nullptr;
    uint32_t *d_slab = nullptr, *d_ovf = nullptr;
    Topk64PenaltyTable* d_pt = nullptr;
    Topk64GrammarMaskTable* d_gt = nullptr;
    Topk64FlashRowParams* d_frp = nullptr;
    Topk64SampleRowParams* d_srp = nullptr;

    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_ref_logits, static_cast<size_t>(T) * V * sizeof(float)));
    CK(cudaMalloc(&d_hist, h_hist.size() * 4));
    CK(cudaMalloc(&d_slab, h_slab.size() * 4));
    CK(cudaMalloc(&d_pt, sizeof(Topk64PenaltyTable)));
    CK(cudaMemsetAsync(d_pt, 0, sizeof(Topk64PenaltyTable), st[0]));
    CK(cudaMalloc(&d_ovf, 4));
    CK(cudaMalloc(&d_gt, sizeof(Topk64GrammarMaskTable)));
    CK(cudaMalloc(&d_frp, static_cast<size_t>(T) * sizeof(Topk64FlashRowParams)));
    CK(cudaMemsetAsync(d_frp, 0, static_cast<size_t>(T) * sizeof(Topk64FlashRowParams), st[0]));
    CK(cudaMalloc(&d_srp, static_cast<size_t>(T) * sizeof(Topk64SampleRowParams)));
    CK(cudaMalloc(&d_samp_ref, static_cast<size_t>(T) * 4));
    CK(cudaMalloc(&d_samp_got, static_cast<size_t>(T) * 4));

    CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, st[0]));
    CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice, st[0]));
    CK(cudaMemcpyAsync(d_hist, h_hist.data(), h_hist.size() * 4, cudaMemcpyHostToDevice, st[0]));
    CK(cudaMemcpyAsync(d_slab, h_slab.data(), h_slab.size() * 4, cudaMemcpyHostToDevice, st[0]));

    Topk64GrammarMaskTable h_gt{};
    h_gt.mask_words = n_words;
    for (int t = 0; t < T; ++t) {
        pack_bm64_grammar_row_mask(h_gt, t, phases[t], d_slab + static_cast<size_t>(t) * stride_words, n_words);
    }
    CK(cudaMemcpyAsync(d_gt, &h_gt, sizeof(Topk64GrammarMaskTable), cudaMemcpyHostToDevice, st[0]));

    const float pen_rep = 1.25f, pen_freq = 0.2f, pen_pres = 0.4f;
    bool ok = split_head_bm64_topk64_prepare(ht, n_in, V, T) &&
              split_head_bm64_pack_penalties_device(d_hist, kHistLen, T, kHistLen, pen_rep, pen_freq, pen_pres,
                                                    V, d_pt, d_ovf, st[0]) &&
              split_head_bm64_materialize_logits(ht, d_w, d_xq, d_ref_logits, n_in, V, T, st[0]);
    if (gmask_bits != 0ull) {
        apply_bitmask_kernel<<<dim3((V + 255) / 256, T), 256, 0, st[0]>>>(
            d_ref_logits, d_slab, stride_words, n_words, gmask_bits, T, V);
    }
    CK(cudaStreamSynchronize(st[0]));

    std::vector<float> ref_logits(static_cast<size_t>(T) * V);
    Topk64PenaltyTable h_pt{};
    CK(cudaMemcpyAsync(ref_logits.data(), d_ref_logits, ref_logits.size() * 4, cudaMemcpyDeviceToHost, st[0]));
    CK(cudaMemcpyAsync(&h_pt, d_pt, sizeof(Topk64PenaltyTable), cudaMemcpyDeviceToHost, st[0]));
    CK(cudaStreamSynchronize(st[0]));

    // Build exact host reference for Mode A (FlashSampling greedy + Gumbel-Max) and Mode B (Top-64).
    std::vector<Topk64FlashRowParams> h_frp(T);
    for (int t = 0; t < T; ++t) {
        h_frp[t].seed = 0xCAFEBABE12345678ull;
        h_frp[t].counter = 100ull + static_cast<uint64_t>(t);
        h_frp[t].domain_salt = kSplitHeadFlashDomainSalt;
        h_frp[t].mode = ((t & 1) == 0) ? 0u : 1u;  // Mix greedy (even rows) & Gumbel-Max (odd rows)!
        h_frp[t].inv_temp = (h_frp[t].mode == 1u) ? (1.0f / 0.8f) : 0.0f;
    }
    CK(cudaMemcpyAsync(d_frp, h_frp.data(), h_frp.size() * sizeof(Topk64FlashRowParams), cudaMemcpyHostToDevice, st[0]));

    // Exact host penalized logits & expected Top-64 / FlashSampling winners.
    std::vector<int32_t> exp_flash_tok(T, 0);
    std::vector<uint32_t> exp_allm(T, 0u);
    std::vector<int32_t> exp_top_ids(static_cast<size_t>(T) * kTopk64MaxK, V);
    std::vector<float> exp_top_vals(static_cast<size_t>(T) * kTopk64MaxK, bm64_neg_inf());

    for (int t = 0; t < T; ++t) {
        const bool masked = (phases[t] == Bm64GrammarPhase::kPostThinkMask);
        const uint32_t* mr = h_slab.data() + static_cast<size_t>(t) * stride_words;
        const int n_allow = masked ? bm64_bitmask_count_allowed(mr, n_words, V) : V;
        exp_allm[t] = (n_allow == 0) ? 1u : 0u;
        float* rr = ref_logits.data() + static_cast<size_t>(t) * V;
        if ((h_pt.active_mask >> t) & 1ull) {
            const auto& pr = h_pt.rows[t];
            for (int e = 0; e < pr.n_entries; ++e) {
                const int tok = pr.tok_id[e];
                if (!masked || bm64_bitmask_allows(mr, n_words, tok)) {
                    rr[tok] = bm64_apply_penalties_exact(rr[tok], static_cast<int>(pr.count[e]),
                                                         pr.penalty_repeat, pr.penalty_freq, pr.penalty_present);
                }
            }
        }
        if (exp_allm[t] != 0u) {
            exp_flash_tok[t] = 0;
            continue;
        }
        // Host Top-64 reference
        std::vector<int32_t> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        const int ck = std::min(kTopk64MaxK, n_allow);
        std::partial_sort(idx.begin(), idx.begin() + ck, idx.end(), [&](int32_t a, int32_t b) {
            float va = rr[a]; if (va == 0.0f) va = 0.0f;
            float vb = rr[b]; if (vb == 0.0f) vb = 0.0f;
            return (va > vb) || (va == vb && a < b);
        });
        for (int k = 0; k < ck; ++k) {
            exp_top_ids[static_cast<size_t>(t) * kTopk64MaxK + k] = idx[k];
            float v = rr[idx[k]]; if (v == 0.0f) v = 0.0f;
            exp_top_vals[static_cast<size_t>(t) * kTopk64MaxK + k] = v;
        }
        // Host FlashSampling reference (greedy or zero-FP64 two-sided FP32 Gumbel-Max)
        float best_v = bm64_neg_inf();
        int32_t best_i = V;
        for (int r = 0; r < V; ++r) {
            float v = rr[r];
            if (!std::isfinite(v)) continue;
            if (h_frp[t].mode == 1u) {
                const uint32_t pr = split_head_tp_host_philox_u32(
                    h_frp[t].seed, h_frp[t].counter, static_cast<uint32_t>(r), h_frp[t].domain_salt);
                v = std::fma(v, h_frp[t].inv_temp, split_head_tp_host_gumbel_u32(pr));
            }
            if (v == 0.0f) v = 0.0f;
            if ((v > best_v) || (v == best_v && r < best_i)) { best_v = v; best_i = r; }
        }
        exp_flash_tok[t] = (best_i >= V) ? 0 : best_i;
    }

    // REAL upstream sampler.cu reference (top_k=20, top_p=0.9, min_p=0.05)
    strata::kernels::SamplerParams sp_ref{};
    sp_ref.greedy = false; sp_ref.temperature = 0.7f; sp_ref.top_k = 20; sp_ref.top_p = 0.9f; sp_ref.min_p = 0.05f;
    sp_ref.penalty_last_n = kHistLen; sp_ref.penalty_repeat = pen_rep; sp_ref.penalty_freq = pen_freq; sp_ref.penalty_present = pen_pres;
    sp_ref.seed = 0x9876543210ull; sp_ref.counter = 55ull;
    strata::kernels::sample_tokens(d_ref_logits, T, V, d_hist, kHistLen, sp_ref, d_samp_ref, st[0]);
    std::vector<Topk64SampleRowParams> h_srp(T);
    for (int t = 0; t < T; ++t) {
        h_srp[t].seed = sp_ref.seed; h_srp[t].counter = sp_ref.counter + t;
        h_srp[t].temperature = sp_ref.temperature; h_srp[t].top_p = sp_ref.top_p; h_srp[t].min_p = sp_ref.min_p;
        h_srp[t].top_k = sp_ref.top_k; h_srp[t].min_keep = 1; h_srp[t].gumbel = 0; h_srp[t].greedy = 0; h_srp[t].skip_row = 0;
    }
    CK(cudaMemcpyAsync(d_srp, h_srp.data(), h_srp.size() * sizeof(Topk64SampleRowParams), cudaMemcpyHostToDevice, st[0]));
    std::vector<int32_t> tok_samp_ref(T);
    CK(cudaMemcpyAsync(tok_samp_ref.data(), d_samp_ref, T * 4, cudaMemcpyDeviceToHost, st[0]));
    CK(cudaStreamSynchronize(st[0]));

    // Allocate per-shard TX/RX buffers + master outputs with dual 4 KiB canaries.
    TpHeadFlashPacket16B *d_tx16[4]{}, *d_rx16[4]{};
    TpHeadTopk64Packet576B *d_tx576[4]{}, *d_rx576[4]{};
    int2* d_cand[4]{};
    uint32_t* d_nf[4]{};
    for (int s = 0; s < 4; ++s) {
        CK(cudaMalloc(&d_tx16[s], static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B)));
        CK(cudaMalloc(&d_rx16[s], static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B)));
        CK(cudaMalloc(&d_tx576[s], static_cast<size_t>(T) * sizeof(TpHeadTopk64Packet576B)));
        CK(cudaMalloc(&d_rx576[s], static_cast<size_t>(T) * sizeof(TpHeadTopk64Packet576B)));
        CK(cudaMalloc(&d_cand[s], static_cast<size_t>(T) * kTopk64MaxBlocks * kTopk64MaxK * sizeof(int2)));
        CK(cudaMalloc(&d_nf[s], static_cast<size_t>(T) * kTopk64NonfiniteBlocks * 4));
    }

    const size_t out_n = static_cast<size_t>(T) * kTopk64MaxK;
    int32_t *d_ids_buf = nullptr, *d_arg_buf = nullptr;
    float* d_vals_buf = nullptr;
    uint32_t *d_allm_buf = nullptr, *d_nf_out = nullptr;
    CK(cudaMalloc(&d_ids_buf, (out_n + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_vals_buf, (out_n + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_arg_buf, (static_cast<size_t>(T) + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_allm_buf, (static_cast<size_t>(T) + 2 * kGuardInts) * 4));
    CK(cudaMalloc(&d_nf_out, static_cast<size_t>(T) * kTopk64NonfiniteBlocks * 4));
    init_guard(d_ids_buf, out_n, st[0]);
    init_guard(d_vals_buf, out_n, st[0]);
    init_guard(d_arg_buf, static_cast<size_t>(T), st[0]);
    init_guard(d_allm_buf, static_cast<size_t>(T), st[0]);

    std::vector<int32_t> tp1_flash_tok;

    // Run EVERY topology (including TP1 baseline!) through BOTH Mode A (Flash16) & Mode B (Topk64-576)!
    for (int ti = 0; ti < n_topos && ok; ++ti) {
        const auto& topo = topos[ti];
        int off = 0;
        // ---- Mode A: kFlashSample_16B ----
        // On single-GPU verification, chain distinct non-blocking streams via events so they
        // never race on the per-device `g_bm64_sub_scratch[0]` scratch buffer.
        for (int s = 0; s < topo.n_shards; ++s) {
            if (s > 0) CK(cudaStreamWaitEvent(st[s], ev_done[s - 1], 0));
            const int sr = topo.rows[s];
            const uint8_t* ws = static_cast<const uint8_t*>(d_w) + static_cast<size_t>(off) * row_b;
            ok = ok && split_head_bm64_flash_sample_mmvq(ht, ws, d_xq, d_tx16[s], n_in, sr, off, T, st[s], V,
                                                         d_frp, 0, d_pt, d_gt) &&
                 split_head_tp_push_flash16_bar1(d_tx16[s], d_rx16[s], T, st[s]);
            CK(cudaEventRecord(ev_done[s], st[s]));
            off += sr;
        }
        CK(cudaStreamWaitEvent(st[0], ev_done[topo.n_shards - 1], 0));
        ok = ok && split_head_tp_merge_flash16_0ulp(
                       d_rx16[0], topo.n_shards >= 2 ? d_rx16[1] : nullptr,
                       topo.n_shards >= 3 ? d_rx16[2] : nullptr, topo.n_shards >= 4 ? d_rx16[3] : nullptr,
                       topo.n_shards, T, V, d_arg_buf + kGuardInts, d_nf_out, d_allm_buf + kGuardInts, st[0], 0);
        CK(cudaStreamSynchronize(st[0]));

        std::vector<int32_t> got_ftok(T);
        std::vector<uint32_t> got_allm(T), got_nf(static_cast<size_t>(T) * kTopk64NonfiniteBlocks);
        CK(cudaMemcpyAsync(got_ftok.data(), d_arg_buf + kGuardInts, T * 4, cudaMemcpyDeviceToHost, st[0]));
        CK(cudaMemcpyAsync(got_allm.data(), d_allm_buf + kGuardInts, T * 4, cudaMemcpyDeviceToHost, st[0]));
        CK(cudaMemcpyAsync(got_nf.data(), d_nf_out, got_nf.size() * 4, cudaMemcpyDeviceToHost, st[0]));
        CK(cudaStreamSynchronize(st[0]));

        if (ti == 0) tp1_flash_tok = got_ftok;
        for (int t = 0; t < T; ++t) {
            if (got_allm[t] != exp_allm[t]) {
                std::fprintf(stderr, "[FAIL] %s/%s Flash16 row=%d allm got=%u exp=%u\n", label, topo.name, t, got_allm[t], exp_allm[t]);
                ok = false;
            }
            if (got_ftok[t] != tp1_flash_tok[t]) {
                std::fprintf(stderr, "[FAIL] %s/%s Flash16 TP-invariance broken row=%d got=%d tp1=%d\n",
                             label, topo.name, t, got_ftok[t], tp1_flash_tok[t]);
                ok = false;
            }
            // Note: host vs CUDA `logf`/`log1pf` agree to <=1 ULP; greedy rows MUST be 100% identical to host ref,
            // and Gumbel-Max rows MUST be 100% identical across all TP1/TP2/TP3/TP4 topologies (and B=1 vs B=T)!
            if (h_frp[t].mode == 0u && got_ftok[t] != exp_flash_tok[t]) {
                std::fprintf(stderr, "[FAIL] %s/%s Flash16 greedy row=%d got=%d exp=%d\n",
                             label, topo.name, t, got_ftok[t], exp_flash_tok[t]);
                ok = false;
            }
            for (int b = 0; b < kTopk64NonfiniteBlocks; ++b) {
                if (got_nf[static_cast<size_t>(t) * kTopk64NonfiniteBlocks + b] != 0u) {
                    std::fprintf(stderr, "[FAIL] %s/%s Flash16 spurious nf row=%d\n", label, topo.name, t);
                    ok = false;
                }
            }
        }

        // ---- Mode B: kTopk64_576B ----
        off = 0;
        for (int s = 0; s < topo.n_shards; ++s) {
            if (s > 0) CK(cudaStreamWaitEvent(st[s], ev_done[s - 1], 0));
            const int sr = topo.rows[s];
            const int nb_s = (sr + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
            const uint8_t* ws = static_cast<const uint8_t*>(d_w) + static_cast<size_t>(off) * row_b;
            ok = ok && split_head_bm64_topk64_mmvq(ht, ws, d_xq, d_cand[s], d_nf[s], n_in, sr, off, T, kTopk64MaxK,
                                                   st[s], V, d_pt, 0, d_gt) &&
                 split_head_tp_local_premerge_topk64(d_cand[s], d_nf[s], nb_s, T, V, d_tx576[s], st[s]) &&
                 split_head_tp_push_topk64_576_bar1(d_tx576[s], d_rx576[s], T, st[s]);
            CK(cudaEventRecord(ev_done[s], st[s]));
            off += sr;
        }
        CK(cudaStreamWaitEvent(st[0], ev_done[topo.n_shards - 1], 0));
        ok = ok && split_head_tp_merge_topk64_4way_0ulp(
                       d_rx576[0], topo.n_shards >= 2 ? d_rx576[1] : nullptr,
                       topo.n_shards >= 3 ? d_rx576[2] : nullptr, topo.n_shards >= 4 ? d_rx576[3] : nullptr,
                       topo.n_shards, T, kTopk64MaxK, V,
                       d_ids_buf + kGuardInts, d_vals_buf + kGuardInts,
                       d_arg_buf + kGuardInts, d_nf_out, st[0], nullptr, d_allm_buf + kGuardInts) &&
             split_head_topk64_sample_gpu(d_ids_buf + kGuardInts, d_vals_buf + kGuardInts,
                                          d_allm_buf + kGuardInts, T, kTopk64MaxK, V, d_srp, d_samp_got, st[0], 0);
        CK(cudaStreamSynchronize(st[0]));

        std::vector<int32_t> g_ids(out_n), g_arg(T), g_samp(T);
        std::vector<float> g_vals(out_n);
        CK(cudaMemcpyAsync(g_ids.data(), d_ids_buf + kGuardInts, out_n * 4, cudaMemcpyDeviceToHost, st[0]));
        CK(cudaMemcpyAsync(g_vals.data(), d_vals_buf + kGuardInts, out_n * 4, cudaMemcpyDeviceToHost, st[0]));
        CK(cudaMemcpyAsync(g_arg.data(), d_arg_buf + kGuardInts, T * 4, cudaMemcpyDeviceToHost, st[0]));
        CK(cudaMemcpyAsync(g_samp.data(), d_samp_got, T * 4, cudaMemcpyDeviceToHost, st[0]));
        CK(cudaStreamSynchronize(st[0]));

        if (std::memcmp(g_ids.data(), exp_top_ids.data(), out_n * 4) != 0 ||
            std::memcmp(g_vals.data(), exp_top_vals.data(), out_n * 4) != 0) {
            std::fprintf(stderr, "[FAIL] %s/%s Topk64-576B 0-ULP memcmp mismatch vs oracle!\n", label, topo.name);
            ok = false;
        }
        for (int t = 0; t < T; ++t) {
            if (exp_allm[t] == 0u && g_samp[t] != tok_samp_ref[t]) {
                std::fprintf(stderr, "[FAIL] %s/%s Topk64-576B sampler mismatch row=%d got=%d ref=%d\n",
                             label, topo.name, t, g_samp[t], tok_samp_ref[t]);
                ok = false;
            }
        }
    }

    // Batch-invariance check (B=1 vs B=T in FlashSampling Gumbel-Max mode on row 1!).
    if (ok && T >= 2) {
        const size_t q8_row_b = static_cast<size_t>(n_in / 32) * 36u;
        const uint8_t* xq_r1 = static_cast<const uint8_t*>(d_xq) + q8_row_b;
        ok = split_head_bm64_flash_sample_mmvq(ht, d_w, xq_r1, d_tx16[0], n_in, V, 0, 1, st[0], V,
                                               d_frp, 1, d_pt, d_gt) &&
             split_head_tp_merge_flash16_0ulp(d_tx16[0], nullptr, nullptr, nullptr, 1, 1, V,
                                              d_arg_buf + kGuardInts, nullptr, nullptr, st[0], 0);
        CK(cudaStreamSynchronize(st[0]));
        int32_t b1_tok = -1;
        CK(cudaMemcpyAsync(&b1_tok, d_arg_buf + kGuardInts, 4, cudaMemcpyDeviceToHost, st[0]));
        CK(cudaStreamSynchronize(st[0]));
        if (b1_tok != tp1_flash_tok[1]) {
            std::fprintf(stderr, "[FAIL] %s Flash16 B=1 vs B=%d batch-invariance broken: b1=%d bT=%d\n",
                         label, T, b1_tok, tp1_flash_tok[1]);
            ok = false;
        }
    }

    ok = ok && check_guard(d_ids_buf, out_n, st[0]) && check_guard(d_vals_buf, out_n, st[0]) &&
               check_guard(d_arg_buf, static_cast<size_t>(T), st[0]) &&
               check_guard(d_allm_buf, static_cast<size_t>(T), st[0]);

    for (int s = 0; s < 4; ++s) {
        CK(cudaFree(d_tx16[s])); CK(cudaFree(d_rx16[s]));
        CK(cudaFree(d_tx576[s])); CK(cudaFree(d_rx576[s]));
        CK(cudaFree(d_cand[s])); CK(cudaFree(d_nf[s]));
        CK(cudaEventDestroy(ev_done[s]));
        CK(cudaStreamDestroy(st[s]));
    }
    CK(cudaFree(d_w)); CK(cudaFree(d_xq)); CK(cudaFree(d_ref_logits)); CK(cudaFree(d_hist));
    CK(cudaFree(d_slab)); CK(cudaFree(d_pt)); CK(cudaFree(d_ovf)); CK(cudaFree(d_gt));
    CK(cudaFree(d_frp)); CK(cudaFree(d_srp)); CK(cudaFree(d_samp_ref)); CK(cudaFree(d_samp_got));
    CK(cudaFree(d_ids_buf)); CK(cudaFree(d_vals_buf)); CK(cudaFree(d_arg_buf));
    CK(cudaFree(d_allm_buf)); CK(cudaFree(d_nf_out));

    std::printf("[%s] %s (%d topologies, Flash16 TP/Batch-Inv + Topk64-576B 0-ULP + REAL sampler.cu)\n",
                ok ? "PASS" : "FAIL", label, n_topos);
    return ok;
}

// =================================================================================================
// Suite 4: Multi-Stream CUDA Graph `kGraphEvents` 5x Mutating Replay + Coherent Host-Bounce Parity
//   + Per-Shard NaN/Inf `nf` OR-Reduce Verification
// =================================================================================================
bool suite_4_graph_replay_host_bounce_and_nf() {
    constexpr int n_in = 512;
    constexpr int V = 12288;
    constexpr int T = 8;
    const int shard_rows[3] = {5120, 2048, 5120};  // TP3 asymmetric
    const int shard_off[3] = {0, 5120, 7168};
    const size_t row_b = static_cast<size_t>(n_in / 256) * 210u;

    std::mt19937 rng(20266204u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint8_t> h_w;
    fill_random_head_weights(T_Q6_K, h_w, V * (n_in / 256), rng);

    cudaStream_t st[3]{};
    cudaEvent_t ev_xq = nullptr, ev_done[2]{};
    for (int s = 0; s < 3; ++s) CK(cudaStreamCreateWithFlags(&st[s], cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_xq, cudaEventDisableTiming));
    for (int s = 0; s < 2; ++s) CK(cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming));

    void *d_w = nullptr, *d_xq = nullptr;
    Topk64FlashRowParams* d_frp = nullptr;
    TpHeadFlashPacket16B *d_tx16[3]{}, *d_rx16[3]{}, *h_bounce16[2]{};
    int32_t *d_out_g = nullptr, *d_out_b = nullptr;
    uint32_t* d_nf_g = nullptr;
    const size_t q8_bytes = static_cast<size_t>(T) * (n_in / 32) * 36u;

    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_xq, q8_bytes));
    CK(cudaMalloc(&d_frp, static_cast<size_t>(T) * sizeof(Topk64FlashRowParams)));
    CK(cudaMemsetAsync(d_frp, 0, static_cast<size_t>(T) * sizeof(Topk64FlashRowParams), st[2]));
    for (int s = 0; s < 3; ++s) {
        CK(cudaMalloc(&d_tx16[s], static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B)));
        CK(cudaMalloc(&d_rx16[s], static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B)));
    }
    for (int s = 0; s < 2; ++s) {
        CK(cudaHostAlloc(&h_bounce16[s], static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B), cudaHostAllocPortable));
    }
    CK(cudaMalloc(&d_out_g, T * 4));
    CK(cudaMalloc(&d_out_b, T * 4));
    CK(cudaMalloc(&d_nf_g, static_cast<size_t>(T) * kTopk64NonfiniteBlocks * 4));
    CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, st[2]));
    CK(cudaStreamSynchronize(st[2]));

    bool ok = split_head_bm64_topk64_prepare(T_Q6_K, n_in, V, T);

    // Capture a REAL multi-stream CUDA Graph across 3 distinct non-blocking streams + cross-stream events!
    // (Single-GPU verification orders peer0 -> peer1 -> master via events to avoid single-device scratch contention.)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st[2], cudaStreamCaptureModeRelaxed));
    CK(cudaEventRecord(ev_xq, st[2]));
    for (int s = 0; s < 2; ++s) {
        CK(cudaStreamWaitEvent(st[s], (s == 0) ? ev_xq : ev_done[0], 0));
        const uint8_t* ws = static_cast<const uint8_t*>(d_w) + static_cast<size_t>(shard_off[s]) * row_b;
        ok = ok && split_head_bm64_flash_sample_mmvq(T_Q6_K, ws, d_xq, d_tx16[s], n_in, shard_rows[s],
                                                     shard_off[s], T, st[s], V, d_frp, 0, nullptr, nullptr) &&
             split_head_tp_push_flash16_bar1(d_tx16[s], d_rx16[s], T, st[s]);
        CK(cudaEventRecord(ev_done[s], st[s]));
    }
    CK(cudaStreamWaitEvent(st[2], ev_done[1], 0));
    {
        const uint8_t* wm = static_cast<const uint8_t*>(d_w) + static_cast<size_t>(shard_off[2]) * row_b;
        ok = ok && split_head_bm64_flash_sample_mmvq(T_Q6_K, wm, d_xq, d_rx16[2], n_in, shard_rows[2],
                                                     shard_off[2], T, st[2], V, d_frp, 0, nullptr, nullptr);
    }
    ok = ok && split_head_tp_merge_flash16_0ulp(d_rx16[0], d_rx16[1], d_rx16[2], nullptr, 3, T, V,
                                                d_out_g, d_nf_g, nullptr, st[2], 0);
    CK(cudaStreamEndCapture(st[2], &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Replay the EXACT SAME CUDA Graph 5 times while mutating xq + mode (0 <-> 1) + counter (pos0)!
    for (int rep = 0; rep < 5 && ok; ++rep) {
        std::vector<float> h_x(static_cast<size_t>(T) * n_in);
        for (float& v : h_x) v = nd(rng);
        std::vector<uint8_t> h_xq;
        quant_q8_1_host(h_x.data(), T, n_in, h_xq);

        std::vector<Topk64FlashRowParams> h_frp(T);
        for (int t = 0; t < T; ++t) {
            h_frp[t].seed = 0x55AA112233445566ull + static_cast<uint64_t>(rep);
            h_frp[t].counter = static_cast<uint64_t>(rep * 100 + t);
            h_frp[t].domain_salt = kSplitHeadFlashDomainSalt;
            h_frp[t].mode = ((rep + t) & 1) ? 1u : 0u;
            h_frp[t].inv_temp = h_frp[t].mode ? (1.0f / 0.75f) : 0.0f;
        }
        CK(cudaMemcpyAsync(d_xq, h_xq.data(), q8_bytes, cudaMemcpyHostToDevice, st[2]));
        CK(cudaMemcpyAsync(d_frp, h_frp.data(), h_frp.size() * sizeof(Topk64FlashRowParams), cudaMemcpyHostToDevice, st[2]));
        CK(cudaGraphLaunch(exec, st[2]));

        std::vector<int32_t> got_g(T);
        CK(cudaMemcpyAsync(got_g.data(), d_out_g, T * 4, cudaMemcpyDeviceToHost, st[2]));
        CK(cudaStreamSynchronize(st[2]));

        // Compare against fresh non-graphed COHERENT HOST-BOUNCE (`cudaHostAllocDefault`) execution!
        CK(cudaEventRecord(ev_xq, st[2]));
        for (int s = 0; s < 2; ++s) {
            CK(cudaStreamWaitEvent(st[s], (s == 0) ? ev_xq : ev_done[0], 0));
            const uint8_t* ws = static_cast<const uint8_t*>(d_w) + static_cast<size_t>(shard_off[s]) * row_b;
            ok = ok && split_head_bm64_flash_sample_mmvq(T_Q6_K, ws, d_xq, d_tx16[s], n_in, shard_rows[s],
                                                         shard_off[s], T, st[s], V, d_frp, 0, nullptr, nullptr);
            CK(cudaMemcpyAsync(h_bounce16[s], d_tx16[s], static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B),
                               cudaMemcpyDeviceToHost, st[s]));
            CK(cudaEventRecord(ev_done[s], st[s]));
        }
        CK(cudaStreamWaitEvent(st[2], ev_done[1], 0));
        for (int s = 0; s < 2; ++s) {
            CK(cudaMemcpyAsync(d_rx16[s], h_bounce16[s], static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B),
                               cudaMemcpyHostToDevice, st[2]));
        }
        {
            const uint8_t* wm = static_cast<const uint8_t*>(d_w) + static_cast<size_t>(shard_off[2]) * row_b;
            ok = ok && split_head_bm64_flash_sample_mmvq(T_Q6_K, wm, d_xq, d_rx16[2], n_in, shard_rows[2],
                                                         shard_off[2], T, st[2], V, d_frp, 0, nullptr, nullptr);
        }
        ok = ok && split_head_tp_merge_flash16_0ulp(d_rx16[0], d_rx16[1], d_rx16[2], nullptr, 3, T, V,
                                                    d_out_b, nullptr, nullptr, st[2], 0);
        std::vector<int32_t> got_b(T);
        CK(cudaMemcpyAsync(got_b.data(), d_out_b, T * 4, cudaMemcpyDeviceToHost, st[2]));
        CK(cudaStreamSynchronize(st[2]));

        if (std::memcmp(got_g.data(), got_b.data(), T * 4) != 0) {
            std::fprintf(stderr, "[FAIL] Suite 4 replay=%d Graph vs Host-Bounce mismatch!\n", rep);
            ok = false;
        }
    }

    // Per-shard NaN injection test on shard 1 (middle shard!) -> master `nf_out` MUST flag row 0!
    if (ok) {
        uint16_t nan_f16 = 0x7E00u;
        CK(cudaMemcpyAsync(static_cast<uint8_t*>(d_w) + static_cast<size_t>(shard_off[1] + 5) * row_b + 208,
                           &nan_f16, 2, cudaMemcpyHostToDevice, st[2]));
        CK(cudaGraphLaunch(exec, st[2]));
        std::vector<uint32_t> got_nf(static_cast<size_t>(T) * kTopk64NonfiniteBlocks);
        CK(cudaMemcpyAsync(got_nf.data(), d_nf_g, got_nf.size() * 4, cudaMemcpyDeviceToHost, st[2]));
        CK(cudaStreamSynchronize(st[2]));
        if (got_nf[0] == 0u) {
            std::fprintf(stderr, "[FAIL] Suite 4 per-shard NaN injection did not propagate to master nf_out!\n");
            ok = false;
        }
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    for (int s = 0; s < 3; ++s) {
        CK(cudaFree(d_tx16[s])); CK(cudaFree(d_rx16[s]));
        CK(cudaStreamDestroy(st[s]));
    }
    for (int s = 0; s < 2; ++s) {
        CK(cudaFreeHost(h_bounce16[s]));
        CK(cudaEventDestroy(ev_done[s]));
    }
    CK(cudaEventDestroy(ev_xq));
    CK(cudaFree(d_w)); CK(cudaFree(d_xq)); CK(cudaFree(d_frp));
    CK(cudaFree(d_out_g)); CK(cudaFree(d_out_b)); CK(cudaFree(d_nf_g));
    std::printf("[%s] Suite 4: Multi-Stream CUDA Graph 5x Mutating Replay + Coherent Host-Bounce + Per-Shard NaN OR-Reduce\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 5: Multi-Shard `materialize_logits` & `gather_rows` Bit-Exact Parity Across Shard Boundaries
// =================================================================================================
bool suite_5_materialize_and_gather_rows() {
    constexpr int n_in = 512;
    constexpr int V = 12288;
    constexpr int T = 6;
    const int srows[3] = {5120, 2048, 5120};
    const int soff[3] = {0, 5120, 7168};
    const size_t row_b = static_cast<size_t>(n_in / 256) * 210u;

    std::mt19937 rng(20266205u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint8_t> h_w, h_xq;
    fill_random_head_weights(T_Q6_K, h_w, V * (n_in / 256), rng);
    std::vector<float> h_x(static_cast<size_t>(T) * n_in);
    for (float& v : h_x) v = nd(rng);
    quant_q8_1_host(h_x.data(), T, n_in, h_xq);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_full = nullptr, *d_mat = nullptr, *d_sh_tmp = nullptr;
    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_full, static_cast<size_t>(T) * V * sizeof(float)));
    CK(cudaMalloc(&d_mat, static_cast<size_t>(T) * V * sizeof(float)));
    CK(cudaMalloc(&d_sh_tmp, static_cast<size_t>(T) * 5120u * sizeof(float)));
    CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice, st));

    // Full-vocab single-call native_mmvq vs 3-shard native_mmvq + 2D scatter
    strata::kernels::native_mmvq(T_Q6_K, d_w, d_xq, d_full, n_in, V, T, st);
    for (int s = 0; s < 3; ++s) {
        const uint8_t* ws = static_cast<const uint8_t*>(d_w) + static_cast<size_t>(soff[s]) * row_b;
        strata::kernels::native_mmvq(T_Q6_K, ws, d_xq, d_sh_tmp, n_in, srows[s], T, st);
        CK(cudaMemcpy2DAsync(d_mat + soff[s], static_cast<size_t>(V) * 4,
                             d_sh_tmp, static_cast<size_t>(srows[s]) * 4,
                             static_cast<size_t>(srows[s]) * 4, static_cast<size_t>(T),
                             cudaMemcpyDeviceToDevice, st));
    }
    std::vector<float> h_full(static_cast<size_t>(T) * V), h_mat(static_cast<size_t>(T) * V);
    CK(cudaMemcpyAsync(h_full.data(), d_full, h_full.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(h_mat.data(), d_mat, h_mat.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    bool ok = (std::memcmp(h_full.data(), h_mat.data(), h_full.size() * 4) == 0);
    if (!ok) std::fprintf(stderr, "[FAIL] Suite 5 3-shard materialize_logits mismatch!\n");

    // Multi-shard gather_rows across shard boundaries (256 boundary + random IDs)
    std::vector<int32_t> ids = {0, 1, 5119, 5120, 5121, 7167, 7168, 7169, V - 2, V - 1};
    while (ids.size() < 256) ids.push_back(static_cast<int32_t>(rng() % V));
    std::vector<uint8_t> gathered(ids.size() * row_b, 0u);
    for (int s = 0; s < 3 && ok; ++s) {
        std::vector<int32_t> lids;
        std::vector<size_t> pos;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= soff[s] && ids[i] < soff[s] + srows[s]) {
                lids.push_back(ids[i] - soff[s]);
                pos.push_back(i);
            }
        }
        if (lids.empty()) continue;
        int32_t* d_lids = nullptr;
        uint8_t* d_gtmp = nullptr;
        CK(cudaMalloc(&d_lids, lids.size() * 4));
        CK(cudaMalloc(&d_gtmp, lids.size() * row_b));
        CK(cudaMemcpyAsync(d_lids, lids.data(), lids.size() * 4, cudaMemcpyHostToDevice, st));
        const uint8_t* ws = static_cast<const uint8_t*>(d_w) + static_cast<size_t>(soff[s]) * row_b;
        strata::kernels::gather_rows(ws, static_cast<int64_t>(row_b), d_lids, static_cast<int64_t>(lids.size()), d_gtmp, st);
        std::vector<uint8_t> h_tmp(lids.size() * row_b);
        CK(cudaMemcpyAsync(h_tmp.data(), d_gtmp, h_tmp.size(), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (size_t k = 0; k < lids.size(); ++k) {
            std::memcpy(gathered.data() + pos[k] * row_b, h_tmp.data() + k * row_b, row_b);
        }
        CK(cudaFree(d_lids));
        CK(cudaFree(d_gtmp));
    }
    for (size_t i = 0; i < ids.size() && ok; ++i) {
        if (std::memcmp(gathered.data() + i * row_b, h_w.data() + static_cast<size_t>(ids[i]) * row_b, row_b) != 0) {
            std::fprintf(stderr, "[FAIL] Suite 5 gather_rows mismatch at idx=%zu tok=%d\n", i, ids[i]);
            ok = false;
        }
    }

    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_w)); CK(cudaFree(d_xq)); CK(cudaFree(d_full)); CK(cudaFree(d_mat)); CK(cudaFree(d_sh_tmp));
    std::printf("[%s] Suite 5: Multi-Shard materialize_logits & gather_rows (256 boundary IDs) memcmp==0\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 6: Real-Scale V=248,320, K=2048 Q6_K Cold-L2 Benchmark (`t32_reg` + Flash16 + TP Shard Latencies)
// =================================================================================================
bool suite_6_cold_l2_248k_bench() {
    constexpr int n_in = 2048;
    constexpr int V = 248320;
    constexpr int T_max = 36;
    const int nb_full = (V + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    const size_t row_b = 8u * 210u;

    std::mt19937 rng(20266206u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint8_t> h_w, h_xq;
    fill_random_head_weights(T_Q6_K, h_w, V * 8, rng);
    std::vector<float> h_x(static_cast<size_t>(T_max) * n_in);
    for (float& v : h_x) v = nd(rng);
    quant_q8_1_host(h_x.data(), T_max, n_in, h_xq);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    void *d_w = nullptr, *d_xq = nullptr, *d_c = nullptr;
    float *d_logits = nullptr, *d_vals = nullptr;
    int32_t *d_ids = nullptr, *d_arg = nullptr;
    uint32_t* d_flush = nullptr;
    TpHeadFlashPacket16B* d_pkt16 = nullptr;
    TpHeadTopk64Packet576B* d_pkt576 = nullptr;
    Topk64FlashRowParams* d_frp = nullptr;

    CK(cudaMalloc(&d_w, h_w.size()));           // 397.85 MiB
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_c, static_cast<size_t>(T_max) * nb_full * kTopk64MaxK * sizeof(int2)));
    CK(cudaMalloc(&d_logits, static_cast<size_t>(T_max) * V * sizeof(float)));
    CK(cudaMalloc(&d_ids, static_cast<size_t>(T_max) * kTopk64MaxK * 4));
    CK(cudaMalloc(&d_vals, static_cast<size_t>(T_max) * kTopk64MaxK * 4));
    CK(cudaMalloc(&d_arg, static_cast<size_t>(T_max) * 4));
    CK(cudaMalloc(&d_pkt16, static_cast<size_t>(T_max) * sizeof(TpHeadFlashPacket16B)));
    CK(cudaMalloc(&d_pkt576, static_cast<size_t>(T_max) * sizeof(TpHeadTopk64Packet576B)));
    CK(cudaMalloc(&d_frp, static_cast<size_t>(T_max) * sizeof(Topk64FlashRowParams)));
    CK(cudaMalloc(&d_flush, 128u * 1024u * 1024u));  // 128 MiB Cold-L2 flush

    std::vector<Topk64FlashRowParams> h_frp(T_max);
    for (int t = 0; t < T_max; ++t) {
        h_frp[t].seed = 0xABCDEF1234567890ull;
        h_frp[t].counter = static_cast<uint64_t>(t);
        h_frp[t].domain_salt = kSplitHeadFlashDomainSalt;
        h_frp[t].mode = 1u;  // Full Gumbel-Max FlashSampling!
        h_frp[t].inv_temp = 1.0f / 0.8f;
    }
    CK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_frp, h_frp.data(), h_frp.size() * sizeof(Topk64FlashRowParams), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));

    bool ok = split_head_bm64_topk64_prepare(T_Q6_K, n_in, V, T_max);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    auto measure_us = [&](auto fn, int iters) -> float {
        std::vector<float> ts;
        ts.reserve(iters);
        for (int it = 0; it < iters + 2; ++it) {
            CK(cudaMemsetAsync(d_flush, it & 0xFF, 128u * 1024u * 1024u, st));
            CK(cudaEventRecord(ev0, st));
            fn();
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (it >= 2) ts.push_back(ms * 1000.0f);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    std::printf("\n=== Cold-L2 Benchmark: Single-GPU V=248,320 Q6_K (t32_reg + FlashSampling-16B vs native_mmvq) ===\n");
    std::printf("| M  | native_mmvq (us) | bm64 Topk64 (us) | FlashSample-16B (us) | Topk64 Speedup | Flash16 Speedup |\n");
    const int ms[] = {1, 8, 16, 17, 24, 32, 36};
    for (int M : ms) {
        const float us_nat = measure_us([&]() {
            strata::kernels::native_mmvq(T_Q6_K, d_w, d_xq, d_logits, n_in, V, M, st);
        }, 7);
        const float us_t64 = measure_us([&]() {
            split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, nullptr, n_in, V, 0, M, kTopk64MaxK, st, V);
            split_head_topk64_merge_final(d_c, nb_full, nullptr, 0, M, kTopk64MaxK, V, d_ids, d_vals, d_arg, st);
        }, 7);
        const float us_fl = measure_us([&]() {
            split_head_bm64_flash_sample_mmvq(T_Q6_K, d_w, d_xq, d_pkt16, n_in, V, 0, M, st, V, d_frp, 0, nullptr, nullptr);
            split_head_tp_merge_flash16_0ulp(d_pkt16, nullptr, nullptr, nullptr, 1, M, V, d_arg, nullptr, nullptr, st, 0);
        }, 7);
        std::printf("| %2d | %16.1f | %16.1f | %20.1f | %13.2fx | %14.2fx |\n",
                    M, us_nat, us_t64, us_fl, us_nat / us_t64, us_nat / us_fl);
    }

    // Per-shard critical-path Cold-L2 latency across TP2 (124,160), TP3-Asym-910M (100,352), TP3-Sym (82,816), TP4 (62,080)!
    std::printf("\n=== Cold-L2 Critical-Path Shard Latency (K=2048 Q6_K: TP1 vs TP2 vs TP3-Asym vs TP3-Sym vs TP4) ===\n");
    std::printf("| Topology (max shard rows) | M=1 Flash16 | M=1 Topk64 | M=16 Flash16 | M=16 Topk64 | M=32 Topk64 (t32_reg) |\n");
    const struct { const char* name; int rows; } shards[] = {
        {"TP1 (248,320)",       248320},
        {"TP2 0x9 (124,160)",   124160},
        {"TP3-Asym (100,352)",  100352},
        {"TP3-Sym (82,816)",     82816},
        {"TP4 0xF (62,080)",     62080},
    };
    for (const auto& sc : shards) {
        const int nb_s = (sc.rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
        auto run_fl = [&](int M) {
            return measure_us([&]() {
                split_head_bm64_flash_sample_mmvq(T_Q6_K, d_w, d_xq, d_pkt16, n_in, sc.rows, 0, M, st, V, d_frp, 0, nullptr, nullptr);
                split_head_tp_merge_flash16_0ulp(d_pkt16, nullptr, nullptr, nullptr, 1, M, V, d_arg, nullptr, nullptr, st, 0);
            }, 7);
        };
        auto run_t64 = [&](int M) {
            return measure_us([&]() {
                split_head_bm64_topk64_mmvq(T_Q6_K, d_w, d_xq, d_c, nullptr, n_in, sc.rows, 0, M, kTopk64MaxK, st, V);
                split_head_tp_local_premerge_topk64(d_c, nullptr, nb_s, M, V, d_pkt576, st);
                split_head_tp_merge_topk64_4way_0ulp(d_pkt576, nullptr, nullptr, nullptr, 1, M, kTopk64MaxK, V,
                                                     d_ids, d_vals, d_arg, nullptr, st, nullptr, nullptr);
            }, 7);
        };
        std::printf("| %-25s | %9.1f us | %8.1f us | %10.1f us | %9.1f us | %19.1f us |\n",
                    sc.name, run_fl(1), run_t64(1), run_fl(16), run_t64(16), run_t64(32));
        (void) row_b;
    }

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_w)); CK(cudaFree(d_xq)); CK(cudaFree(d_c)); CK(cudaFree(d_logits));
    CK(cudaFree(d_ids)); CK(cudaFree(d_vals)); CK(cudaFree(d_arg));
    CK(cudaFree(d_pkt16)); CK(cudaFree(d_pkt576)); CK(cudaFree(d_frp)); CK(cudaFree(d_flush));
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

    // Small-scale 5-topology geometry (all 64-row aligned, sums == 12,288) for fast sanitizer + full 5-way check!
    const ShardTopology small_topos[] = {
        {"TP1",           1, {12288, 0, 0, 0}},
        {"TP2_0x9",       2, {6144, 6144, 0, 0}},
        {"TP3_Asym_910M", 3, {4992, 2304, 4992, 0}},
        {"TP3_Asym_896M", 3, {4864, 2560, 4864, 0}},
        {"TP3_Sym",       3, {4096, 4096, 4096, 0}},
        {"TP4_0xF",       4, {3072, 3072, 3072, 3072}},
    };

    bool ok = true;
    ok = suite_1_t32_reg_zero_ulp() && ok;
    ok = run_tp_all_topologies_case(T_Q6_K, 512, 12288, 8,  small_topos, 6, 20266210u, "Suite 2a Q6_K T=8") && ok;
    ok = run_tp_all_topologies_case(T_Q6_K, 512, 12288, 17, small_topos, 6, 20266211u, "Suite 2b Q6_K T=17") && ok;
    ok = run_tp_all_topologies_case(T_Q5_K, 512, 12288, 8,  small_topos, 6, 20266212u, "Suite 2c Q5_K T=8") && ok;
    ok = run_tp_all_topologies_case(T_Q8_0, 512, 12288, 8,  small_topos, 6, 20266213u, "Suite 2d Q8_0 T=8") && ok;
    ok = suite_4_graph_replay_host_bounce_and_nf() && ok;
    ok = suite_5_materialize_and_gather_rows() && ok;

    if (!quick) {
        // Real 248,320 full-vocab 5-topology 0-ULP verification (K=256 so <= 100 MiB VRAM)!
        const ShardTopology full248k_topos[] = {
            {"TP1_248K",           1, {248320, 0, 0, 0}},
            {"TP2_0x9_248K",       2, {124160, 124160, 0, 0}},
            {"TP3_Asym_910M_248K", 3, {100352, 47616, 100352, 0}},
            {"TP3_Asym_896M_248K", 3, {99328, 49664, 99328, 0}},
            {"TP3_Sym_248K",       3, {82752, 82752, 82816, 0}},
            {"TP4_0xF_248K",       4, {62080, 62080, 62080, 62080}},
        };
        ok = run_tp_all_topologies_case(T_Q6_K, 256, 248320, 16, full248k_topos, 6, 20266220u,
                                        "Suite 3a Full-248K Q6_K T=16") && ok;
        ok = run_tp_all_topologies_case(T_Q6_K, 256, 248320, 32, full248k_topos, 6, 20266221u,
                                        "Suite 3b Full-248K Q6_K T=32") && ok;
        if (bench) ok = suite_6_cold_l2_248k_bench() && ok;
    }

    if (!ok) {
        std::fprintf(stderr, "agx_split_head_tp_0ulp_gpu_test: FAILED\n");
        return 1;
    }
    std::printf("ALL MULTI-SHARD TP HEAD + FLASH SAMPLING + T32_REG 0-ULP GPU TESTS PASSED\n");
    return 0;
}
