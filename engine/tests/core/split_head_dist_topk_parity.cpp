// Parity, fallback, and CUDA-graph capture/replay test for Breakthrough #5:
// Distributed Split-Head Top-64 (STRATA_QWEN4_SPLIT_HEAD_DIST_TOPK=1).
//
// Verifies 0-ULP bitwise identity (sampled token + all merged top-64 (id, float_bits) candidates)
// against full materialize_logits() + single-GPU sampling across:
//   - T = 1, 8, 12, 16 (direct + CUDA Graph capture/upload/replay with skip_argmax=true)
//   - Varied temperatures (greedy 0.0, 0.3, 0.7, 1.0, 1.5), top_k (0, 1, 20, 40, 64),
//     top_p (0.7, 0.9, 0.95, 1.0), min_p (0.0, 0.05, 0.15), min_keep (1, 2, 4), gumbel (0/1),
//     and repeat/freq/presence penalties spanning both vocabulary halves
//   - Speculative rejection sampling (sample_split_dist_topk_spec vs sample_tokens_spec & proposal)
//   - Clean fallbacks for top_k > 64, logit_bias (grammar/bans), and >64 total blocks
//   - Post-sampling materialize_logits() / logprobs integrity (split buffers untouched)
//   - Full Qwen4 vocabulary scale (248,320 = 124,160 + 124,160 -> 31 + 31 = 62 <= 64 blocks)
//     including cross-half tie-breaking at the 124,159 / 124,160 seam
#include "strata/core/native_head.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_mmvq_il_v2.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define CK(call)                                                                                                      \
    do {                                                                                                              \
        cudaError_t _e = (call);                                                                                      \
        if (_e != cudaSuccess) {                                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(_e));        \
            return 1;                                                                                                 \
        }                                                                                                             \
    } while (0)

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

float apply_penalties_cpu(float logit, int count, const strata::kernels::SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

int sampled_k_cpu(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < 64) ? top_k : 64;
    return k > n_vocab ? n_vocab : k;
}

uint32_t float_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Compute exact CPU top-k (id, float_bits) in the sampler's strict total order.
void compute_cpu_topk(const float* logits_row, int n_vocab, const int32_t* hist_row, int hist_len,
                      const strata::kernels::SamplerParams& p, int k, std::vector<int2>& out) {
    std::vector<int> counts;
    const int hlen = (hist_row != nullptr && hist_len > 0 && p.penalty_last_n > 0)
                         ? std::min(p.penalty_last_n, hist_len)
                         : 0;
    const int32_t* htail = hlen > 0 ? (hist_row + (hist_len - hlen)) : nullptr;
    if (hlen > 0) {
        counts.assign((size_t) n_vocab, 0);
        for (int i = 0; i < hlen; ++i) {
            const int h = htail[i];
            if (h >= 0 && h < n_vocab) ++counts[(size_t) h];
        }
    }
    struct Cand {
        int id;
        float val;
    };
    std::vector<Cand> cands;
    cands.reserve((size_t) n_vocab);
    for (int v = 0; v < n_vocab; ++v) {
        float s = logits_row[v];
        if (hlen > 0 && counts[(size_t) v] > 0) s = apply_penalties_cpu(s, counts[(size_t) v], p);
        if (std::isnan(s) || s == -INFINITY) continue;
        cands.push_back({v, s});
    }
    auto cmp = [](const Cand& a, const Cand& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    };
    const size_t take = std::min<size_t>((size_t) k, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + take, cands.end(), cmp);
    out.resize((size_t) k);
    for (int i = 0; i < k; ++i) {
        if ((size_t) i < take) {
            out[(size_t) i] = make_int2(cands[(size_t) i].id, (int) float_bits(cands[(size_t) i].val));
        } else {
            out[(size_t) i] = make_int2(0, (int) 0xff800000u);
        }
    }
}

}  // namespace

#ifdef STRATA_Q4_OPT
namespace strata::core {
struct NativeHeadSplitTestPeer {
    static bool init_split(NativeHead& h, int dev0, int peer_dev, const uint8_t* raw, int type, int n_in, int n_out,
                           uint64_t bytes) {
        return h.init_host_bounce_split_from_raw(dev0, peer_dev, raw, type, n_in, n_out, bytes, true);
    }
    static float* peer_logits(const NativeHead& h) { return h.peer_logits_; }
};
}  // namespace strata::core

int main() {
    // 0. Default flag MUST be 0 when unset.
    if (std::getenv("STRATA_QWEN4_SPLIT_HEAD_DIST_TOPK") == nullptr &&
        strata::core::qwen4_split_head_dist_topk_enabled()) {
        std::fprintf(stderr, "FAIL STRATA_QWEN4_SPLIT_HEAD_DIST_TOPK must default to 0\n");
        return 1;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "SKIP split_head_dist_topk_parity: no CUDA device\n");
        return 77;
    }
    CK(cudaSetDevice(0));

    cudaStream_t cs = nullptr;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    // =========================================================================
    // Part 1: Real Q6_K NativeHead split (non-4096-aligned seam: 6144 + 6144 = 12288)
    // across T = 1, 8, 12, 16 (direct + CUDA Graph with skip_argmax=true)
    // =========================================================================
    {
        constexpr int kTypeQ6K = 14;
        constexpr int kNIn = 2048;
        constexpr int kNOut = 12288;  // split_rows0 = 6144 (nb0=2), split_rows1 = 6144 (nb1=2)
        const uint64_t w_bytes = strata::kernels::native_mmvq_weight_bytes(kTypeQ6K, kNIn, kNOut);
        std::vector<uint8_t> h_weights;
        fill_valid_q6_k(h_weights, kNIn, kNOut, 0x51a7beefu);

        strata::core::NativeHead split_head;
        if (!strata::core::NativeHeadSplitTestPeer::init_split(split_head, 0, 0, h_weights.data(), kTypeQ6K, kNIn,
                                                               kNOut, w_bytes)) {
            std::fprintf(stderr, "FAIL init_host_bounce_split_from_raw (12288)\n");
            return 1;
        }

        void* d_ref_weights = nullptr;
        CK(cudaMalloc(&d_ref_weights, w_bytes));
        CK(cudaMemcpy(d_ref_weights, h_weights.data(), w_bytes, cudaMemcpyHostToDevice));

        const int max_t = std::min(16, (int) strata::kernels::kVerifyMaxT);
        const size_t q8_bytes = (size_t) strata::kernels::native_q8_1_bytes(kNIn, max_t);
        const size_t xil_bytes = (size_t) strata::kernels::native_q8_1_il_bytes(kNIn, std::max(4, max_t));
        const size_t logits_bytes = (size_t) max_t * (size_t) kNOut * sizeof(float);
        const size_t arg_bytes = (size_t) strata::kernels::argmax_rows_scratch_bytes(max_t);
        const size_t nf_words = (size_t) max_t * strata::kernels::kNonfiniteBlocks;
        constexpr int kHistLen = 64;

        float* d_mixed = nullptr;
        void *d_xq = nullptr, *d_xil = nullptr;
        float *d_ref_logits = nullptr, *d_split_logits = nullptr;
        float* d_bias = nullptr;
        void* d_arg_scratch = nullptr;
        int32_t *d_ref_out = nullptr, *d_dist_out = nullptr, *d_graph_out = nullptr, *d_hist = nullptr;
        uint32_t* d_split_nf = nullptr;
        int2 *d_dist_topk = nullptr, *d_ref_topk = nullptr;
        CK(cudaMalloc((void**) &d_mixed, (size_t) max_t * kNIn * sizeof(float)));
        CK(cudaMalloc(&d_xq, q8_bytes));
        CK(cudaMalloc(&d_xil, xil_bytes));
        CK(cudaMalloc((void**) &d_ref_logits, logits_bytes));
        CK(cudaMalloc((void**) &d_split_logits, logits_bytes));
        CK(cudaMalloc((void**) &d_bias, (size_t) kNOut * sizeof(float)));
        CK(cudaMalloc(&d_arg_scratch, arg_bytes));
        CK(cudaMemset(d_arg_scratch, 0, arg_bytes));
        CK(cudaMalloc((void**) &d_ref_out, (size_t) max_t * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_dist_out, (size_t) max_t * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_graph_out, (size_t) max_t * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_hist, (size_t) max_t * kHistLen * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_split_nf, nf_words * sizeof(uint32_t)));
        CK(cudaMalloc((void**) &d_dist_topk, (size_t) max_t * 64u * sizeof(int2)));
        CK(cudaMalloc((void**) &d_ref_topk, (size_t) max_t * 64u * sizeof(int2)));

        std::vector<float> h_mixed((size_t) max_t * kNIn);
        uint32_t rng = 0x13572468u;
        for (float& v : h_mixed) v = ((float) (xorshift32(rng) % 2001u) - 1000.0f) * 0.002f;
        CK(cudaMemcpy(d_mixed, h_mixed.data(), h_mixed.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_bias(kNOut, 0.0f);
        h_bias[17] = -100.0f;
        h_bias[6144 + 42] = 2.5f;
        CK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());

        const int test_ts[] = {1, 8, 12, 16};
        for (int T : test_ts) {
            if (T > max_t) continue;

            // Compute single-GPU reference logits for T rows
            strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, T, cs);
            if (strata::kernels::native_mmvq_il_supported(kTypeQ6K, T, kNOut)) {
                if (T >= 2) strata::kernels::native_q8_1_interleave(d_xq, d_xil, kNIn, T, cs);
                strata::kernels::native_mmvq_il_v2_dispatch(kTypeQ6K, d_ref_weights, d_xq, d_xil, d_ref_logits,
                                                            kNIn, kNOut, T, cs);
            } else {
                strata::kernels::native_mmvq(kTypeQ6K, d_ref_weights, d_xq, d_ref_logits, kNIn, kNOut, T, cs);
            }
            CK(cudaStreamSynchronize(cs));
            std::vector<float> h_ref_logits((size_t) T * kNOut);
            CK(cudaMemcpy(h_ref_logits.data(), d_ref_logits, h_ref_logits.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));

            // Capture & 3x replay run_verify_split with skip_argmax=true inside a CUDA Graph!
            CK(cudaMemsetAsync(d_split_logits, 0, logits_bytes, cs));
            CK(cudaMemsetAsync(d_graph_out, 0xff, (size_t) T * sizeof(int32_t), cs));
            CK(cudaMemsetAsync(d_split_nf, 0xff, (size_t) T * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t), cs));
            CK(cudaStreamSynchronize(cs));

            CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
            split_head.run_verify_split(d_xq, d_xil, d_split_logits, 0, T, true, d_arg_scratch, d_graph_out,
                                        d_split_nf, cs, /*skip_argmax=*/true);
            cudaGraph_t gr = nullptr;
            CK(cudaStreamEndCapture(cs, &gr));
            cudaGraphExec_t exec = nullptr;
            CK(cudaGraphInstantiate(&exec, gr, 0));
            CK(cudaGraphDestroy(gr));
            CK(cudaGraphUpload(exec, cs));
            for (int rep = 0; rep < 3; ++rep) CK(cudaGraphLaunch(exec, cs));
            CK(cudaStreamSynchronize(cs));
            CK(cudaGraphExecDestroy(exec));

            // 1a. Verify skip_argmax=true left d_graph_out untouched (-1) and cleared nf flags
            std::vector<int32_t> h_graph_out(T);
            CK(cudaMemcpy(h_graph_out.data(), d_graph_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                if (h_graph_out[t] != -1) {
                    std::fprintf(stderr, "FAIL T=%d skip_argmax=true unexpectedly wrote m_out[%d]=%d\n", T, t,
                                 h_graph_out[t]);
                    return 1;
                }
            }
            std::vector<uint32_t> h_nf((size_t) T * strata::kernels::kNonfiniteBlocks);
            CK(cudaMemcpy(h_nf.data(), d_split_nf, h_nf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (uint32_t f : h_nf) {
                if (f != 0u) {
                    std::fprintf(stderr, "FAIL T=%d skip_argmax=true unexpected nonfinite flag %u\n", T, f);
                    return 1;
                }
            }

            // 1b. Verify run_split_argmax recovers exact greedy argmax without materializing logits
            strata::kernels::argmax_rows(d_ref_logits, T, kNOut, d_arg_scratch, d_ref_out, cs);
            split_head.run_split_argmax(d_split_logits, T, d_arg_scratch, d_dist_out, cs);
            CK(cudaStreamSynchronize(cs));
            std::vector<int32_t> h_ref_arg(T), h_dist_arg(T);
            CK(cudaMemcpy(h_ref_arg.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_dist_arg.data(), d_dist_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (h_ref_arg != h_dist_arg) {
                std::fprintf(stderr, "FAIL T=%d run_split_argmax mismatch\n", T);
                return 1;
            }

            // 1c. Build heterogeneous SamplerSlotRow batch + penalties spanning BOTH halves!
            std::vector<int32_t> h_hist((size_t) T * kHistLen, -1);
            for (int t = 0; t < T; ++t) {
                // Find the top-3 raw tokens in this row so penalties actively move ranks!
                std::vector<int2> raw_top;
                compute_cpu_topk(h_ref_logits.data() + (size_t) t * kNOut, kNOut, nullptr, 0,
                                 strata::kernels::SamplerParams{}, 8, raw_top);
                int32_t* hrow = h_hist.data() + (size_t) t * kHistLen;
                for (int j = 0; j < kHistLen; ++j) {
                    if (j >= kHistLen - 8) {
                        hrow[j] = raw_top[(size_t) (j - (kHistLen - 8))].x;
                    } else if (j >= kHistLen - 16) {
                        hrow[j] = (j & 1) ? (raw_top[0].x) : ((j * 733 + t * 97) % kNOut);
                    } else {
                        hrow[j] = (j == 0) ? -1 : ((j * 193 + t * 17) % kNOut);
                    }
                }
            }
            CK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<strata::kernels::SamplerSlotRow> rows((size_t) T);
            const int ks[] = {0, 1, 20, 40, 64};
            const float temps[] = {0.7f, 0.3f, 1.0f, 1.5f, 0.0f};
            const float top_ps[] = {0.95f, 0.7f, 1.0f, 0.9f};
            const float min_ps[] = {0.0f, 0.05f, 0.15f};
            for (int t = 0; t < T; ++t) {
                auto& r = rows[(size_t) t];
                r.logits_row = t;
                r.out_idx = t;
                auto& p = r.params;
                p.seed = 424242ull + (uint64_t) t * 131ull;
                p.counter = 1000ull + (uint64_t) t * 7ull;
                p.temperature = temps[(size_t) t % 5u];
                p.greedy = (p.temperature <= 0.0f);
                p.top_k = ks[(size_t) t % 5u];
                p.top_p = top_ps[(size_t) t % 4u];
                p.min_p = min_ps[(size_t) t % 3u];
                p.min_keep = 1 + (t % 3);
                p.gumbel = (t % 3 == 1);
                if (t % 2 == 1) {
                    p.penalty_last_n = (t % 4 == 1) ? 16 : 64;
                    p.penalty_repeat = 1.2f;
                    p.penalty_freq = 0.15f;
                    p.penalty_present = 0.08f;
                    r.history = d_hist + (size_t) t * kHistLen;
                    r.history_len = kHistLen;
                }
            }
            int k_stride = 0;
            for (int t = 0; t < T; ++t) {
                const auto& p = rows[(size_t) t].params;
                const int kr = (p.greedy || p.temperature <= 0.0f) ? 1 : sampled_k_cpu(p.top_k, kNOut);
                if (kr > k_stride) k_stride = kr;
            }

            // Run distributed split-head Top-64 (twice back-to-back without host sync to stress ev_dist_host_done_!)
            CK(cudaMemsetAsync(d_dist_out, 0xff, (size_t) T * sizeof(int32_t), cs));
            CK(cudaMemsetAsync(d_dist_topk, 0, (size_t) T * (size_t) k_stride * sizeof(int2), cs));
            if (!split_head.sample_split_dist_topk_slots(d_split_logits, T, rows.data(), T, h_hist.data(), d_hist,
                                                         kHistLen, d_dist_out, cs, d_dist_topk)) {
                std::fprintf(stderr, "FAIL T=%d sample_split_dist_topk_slots returned false\n", T);
                return 1;
            }
            if (!split_head.sample_split_dist_topk_slots(d_split_logits, T, rows.data(), T, h_hist.data(), d_hist,
                                                         kHistLen, d_dist_out, cs, d_dist_topk)) {
                std::fprintf(stderr, "FAIL T=%d back-to-back sample_split_dist_topk_slots returned false\n", T);
                return 1;
            }

            // Reference: full single-GPU logits -> sample_full_topk_slots_for_test AND production sample_tokens
            CK(cudaMemsetAsync(d_ref_out, 0xff, (size_t) T * sizeof(int32_t), cs));
            CK(cudaMemsetAsync(d_ref_topk, 0, (size_t) T * (size_t) k_stride * sizeof(int2), cs));
            if (!strata::kernels::sample_full_topk_slots_for_test(d_ref_logits, kNOut, rows.data(), T, k_stride,
                                                                  d_ref_out, d_ref_topk, cs)) {
                std::fprintf(stderr, "FAIL T=%d sample_full_topk_slots_for_test returned false\n", T);
                return 1;
            }
            CK(cudaStreamSynchronize(cs));

            std::vector<int32_t> h_dist_out(T), h_ref_out(T);
            std::vector<int2> h_dist_topk((size_t) T * (size_t) k_stride), h_ref_topk((size_t) T * (size_t) k_stride);
            CK(cudaMemcpy(h_dist_out.data(), d_dist_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_ref_out.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_dist_topk.data(), d_dist_topk, h_dist_topk.size() * sizeof(int2), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_ref_topk.data(), d_ref_topk, h_ref_topk.size() * sizeof(int2), cudaMemcpyDeviceToHost));

            if (h_dist_out != h_ref_out) {
                for (int t = 0; t < T; ++t) {
                    if (h_dist_out[t] != h_ref_out[t]) {
                        std::fprintf(stderr, "FAIL T=%d row=%d sampled token mismatch: dist=%d ref=%d\n",
                                     T, t, h_dist_out[t], h_ref_out[t]);
                        return 1;
                    }
                }
            }
            if (std::memcmp(h_dist_topk.data(), h_ref_topk.data(), h_dist_topk.size() * sizeof(int2)) != 0) {
                for (size_t i = 0; i < h_dist_topk.size(); ++i) {
                    if (h_dist_topk[i].x != h_ref_topk[i].x || h_dist_topk[i].y != h_ref_topk[i].y) {
                        std::fprintf(stderr, "FAIL T=%d topk[%zu] mismatch: dist=(%d,0x%08x) ref=(%d,0x%08x)\n",
                                     T, i, h_dist_topk[i].x, (unsigned) h_dist_topk[i].y,
                                     h_ref_topk[i].x, (unsigned) h_ref_topk[i].y);
                        return 1;
                    }
                }
            }

            // Also verify against independent production sample_tokens() + independent CPU top-k ground truth!
            for (int t = 0; t < T; ++t) {
                const auto& r = rows[(size_t) t];
                strata::kernels::sample_tokens(d_ref_logits + (size_t) t * kNOut, 1, kNOut, r.history, r.history_len,
                                               r.params, d_ref_out + t, cs);
            }
            CK(cudaStreamSynchronize(cs));
            CK(cudaMemcpy(h_ref_out.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (h_dist_out != h_ref_out) {
                std::fprintf(stderr, "FAIL T=%d mismatch vs production sample_tokens()\n", T);
                return 1;
            }
            for (int t = 0; t < T; ++t) {
                const auto& r = rows[(size_t) t];
                const int kr = (r.params.greedy || r.params.temperature <= 0.0f) ? 1 : sampled_k_cpu(r.params.top_k, kNOut);
                std::vector<int2> cpu_top;
                compute_cpu_topk(h_ref_logits.data() + (size_t) t * kNOut, kNOut,
                                 r.params.penalty_last_n > 0 ? (h_hist.data() + (size_t) t * kHistLen) : nullptr,
                                 kHistLen, r.params, kr, cpu_top);
                for (int i = 0; i < kr; ++i) {
                    const int2 got = h_dist_topk[(size_t) t * (size_t) k_stride + (size_t) i];
                    if (got.x != cpu_top[(size_t) i].x || got.y != cpu_top[(size_t) i].y) {
                        std::fprintf(stderr, "FAIL T=%d row=%d CPU topk[%d] mismatch: dist=(%d,0x%08x) cpu=(%d,0x%08x)\n",
                                     T, t, i, got.x, (unsigned) got.y, cpu_top[(size_t) i].x,
                                     (unsigned) cpu_top[(size_t) i].y);
                        return 1;
                    }
                }
            }

            // 1d. Verify sample_split_dist_topk_uniform (device-only hist_d_ D2H->H2D bounce) vs sample_tokens
            {
                strata::kernels::SamplerParams sp{};
                sp.temperature = 0.7f;
                sp.top_k = 40;
                sp.top_p = 0.95f;
                sp.min_p = 0.02f;
                sp.seed = 987654321ull;
                sp.counter = 777ull;
                sp.penalty_last_n = 32;
                sp.penalty_repeat = 1.15f;
                sp.penalty_freq = 0.1f;
                sp.penalty_present = 0.05f;
                if (!split_head.sample_split_dist_topk_uniform(d_split_logits, T, d_hist, kHistLen, sp, d_dist_out, cs)) {
                    std::fprintf(stderr, "FAIL T=%d sample_split_dist_topk_uniform returned false\n", T);
                    return 1;
                }
                strata::kernels::sample_tokens(d_ref_logits, T, kNOut, d_hist, kHistLen, sp, d_ref_out, cs);
                CK(cudaStreamSynchronize(cs));
                CK(cudaMemcpy(h_dist_out.data(), d_dist_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_ref_out.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (h_dist_out != h_ref_out) {
                    std::fprintf(stderr, "FAIL T=%d sample_split_dist_topk_uniform mismatch\n", T);
                    return 1;
                }
            }

            // 1e. Verify sample_split_dist_topk_spec (both spec and proposal modes!) vs sample_tokens_spec/proposal
            if (T >= 8) {
                strata::kernels::SamplerParams sp{};
                sp.temperature = 0.7f;
                sp.top_k = 32;
                sp.top_p = 0.95f;
                sp.min_p = 0.0f;
                sp.seed = 11223344ull;
                sp.counter = 500ull;
                sp.penalty_last_n = 16;
                sp.penalty_repeat = 1.1f;
                sp.penalty_freq = 0.05f;

                std::vector<int32_t> h_dtok((size_t) (T - 1));
                std::vector<int32_t> h_qbuf((size_t) T * strata::core::kSpecQStride, -1);
                for (int t = 0; t < T; ++t) {
                    std::vector<int2> top4;
                    compute_cpu_topk(h_ref_logits.data() + (size_t) t * kNOut, kNOut,
                                     h_hist.data() + (size_t) t * kHistLen, kHistLen, sp, 4, top4);
                    if (t < T - 1) h_dtok[(size_t) t] = top4[(size_t) (t % 2)].x;
                    int32_t* qrow = h_qbuf.data() + (size_t) t * strata::core::kSpecQStride;
                    auto* qpr = reinterpret_cast<float*>(qrow + strata::core::kSpecQEntries);
                    for (int j = 0; j < strata::core::kSpecQEntries; ++j) {
                        qrow[j] = -1;
                        qpr[j] = 0.0f;
                    }
                    const float probs[4] = {0.20f, 0.15f, 0.10f, 0.05f};
                    for (int j = 0; j < 4; ++j) {
                        qrow[j] = top4[(size_t) j].x;
                        qpr[j] = probs[j];
                    }
                }
                int32_t *d_dtok = nullptr, *d_qbuf = nullptr;
                CK(cudaMalloc((void**) &d_dtok, h_dtok.size() * sizeof(int32_t)));
                CK(cudaMalloc((void**) &d_qbuf, h_qbuf.size() * sizeof(int32_t)));
                CK(cudaMemcpy(d_dtok, h_dtok.data(), h_dtok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_qbuf, h_qbuf.data(), h_qbuf.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

                for (int aug = 0; aug <= 1; ++aug) {
                    const int nq = aug ? T : (T - 1);
                    if (!split_head.sample_split_dist_topk_spec(d_split_logits, T, d_hist, kHistLen, sp, d_dtok, d_qbuf,
                                                                nq, aug != 0, d_dist_out, cs)) {
                        std::fprintf(stderr, "FAIL T=%d aug=%d sample_split_dist_topk_spec returned false\n", T, aug);
                        return 1;
                    }
                    const bool ref_ok = aug
                                            ? strata::kernels::sample_tokens_proposal(d_ref_logits, T, kNOut, d_hist,
                                                                                      kHistLen, sp, d_dtok, d_qbuf, nq,
                                                                                      d_ref_out, cs)
                                            : strata::kernels::sample_tokens_spec(d_ref_logits, T, kNOut, d_hist,
                                                                                  kHistLen, sp, d_dtok, d_qbuf, nq,
                                                                                  d_ref_out, cs);
                    if (!ref_ok) {
                        std::fprintf(stderr, "FAIL T=%d aug=%d reference spec sampler returned false\n", T, aug);
                        return 1;
                    }
                    CK(cudaStreamSynchronize(cs));
                    CK(cudaMemcpy(h_dist_out.data(), d_dist_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(h_ref_out.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    if (h_dist_out != h_ref_out) {
                        std::fprintf(stderr, "FAIL T=%d aug=%d spec rejection token mismatch\n", T, aug);
                        return 1;
                    }
                }
                CK(cudaFree(d_dtok));
                CK(cudaFree(d_qbuf));
            }

            // 1f. Verify clean fallbacks: top_k > 64 AND logit_bias (grammar/bans) MUST return false without touching out!
            {
                CK(cudaMemsetAsync(d_dist_out, 0x77, (size_t) T * sizeof(int32_t), cs));
                CK(cudaStreamSynchronize(cs));
                auto rows_k65 = rows;
                rows_k65[0].params.greedy = false;
                rows_k65[0].params.temperature = 0.7f;
                rows_k65[0].params.top_k = 65;
                if (split_head.sample_split_dist_topk_slots(d_split_logits, T, rows_k65.data(), T, h_hist.data(),
                                                            d_hist, kHistLen, d_dist_out, cs)) {
                    std::fprintf(stderr, "FAIL T=%d top_k=65 should have fallen back to materialize_logits\n", T);
                    return 1;
                }
                auto rows_bias = rows;
                rows_bias[0].params.logit_bias = d_bias;
                if (split_head.sample_split_dist_topk_slots(d_split_logits, T, rows_bias.data(), T, h_hist.data(),
                                                            d_hist, kHistLen, d_dist_out, cs)) {
                    std::fprintf(stderr, "FAIL T=%d logit_bias/grammar should have fallen back to materialize_logits\n", T);
                    return 1;
                }
                std::vector<int32_t> h_untouched(T);
                CK(cudaMemcpy(h_untouched.data(), d_dist_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int t = 0; t < T; ++t) {
                    if (h_untouched[t] != 0x77777777) {
                        std::fprintf(stderr, "FAIL T=%d fallback modified out[%d]=0x%08x\n", T, t,
                                     (unsigned) h_untouched[t]);
                        return 1;
                    }
                }
            }

            // 1g. Verify logprobs / materialize_logits() integrity AFTER distributed Top-64 sampling!
            //     Distributed sampling must NOT clobber d_split_logits or peer_logits_.
            split_head.materialize_logits(d_split_logits, T, cs);
            CK(cudaStreamSynchronize(cs));
            std::vector<float> h_mat_logits((size_t) T * kNOut);
            CK(cudaMemcpy(h_mat_logits.data(), d_split_logits, h_mat_logits.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
            if (std::memcmp(h_mat_logits.data(), h_ref_logits.data(), h_ref_logits.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL T=%d post-sampling materialize_logits() corrupted logits!\n", T);
                return 1;
            }
        }

        // 1h. Async back-to-back distributed Top-64 calls without manual stream sync + immediate unload()
        //     Exercises post-merge ev_dist_host_done_ fencing (P1-B) and top-of-unload() sync ordering (P1-A).
        {
            const int T_async = std::min(max_t, 8);
            strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, T_async, cs);
            if (T_async >= 2 && strata::kernels::native_mmvq_il_supported(kTypeQ6K, T_async, kNOut)) {
                strata::kernels::native_q8_1_interleave(d_xq, d_xil, kNIn, T_async, cs);
            }
            split_head.run_verify_split(d_xq, d_xil, d_split_logits, 0, T_async, true, d_arg_scratch, d_graph_out,
                                        d_split_nf, cs, /*skip_argmax=*/true);
            strata::kernels::SamplerParams pa{};
            pa.greedy = false;
            pa.temperature = 0.7f;
            pa.top_k = 40;
            pa.top_p = 0.95f;
            pa.min_p = 0.05f;
            pa.penalty_last_n = 16;
            pa.penalty_repeat = 1.1f;
            pa.seed = 0x55aa1234u;
            pa.counter = 7u;
            if (!split_head.sample_split_dist_topk_uniform(d_split_logits, T_async, d_hist, kHistLen, pa, d_dist_out, cs)) {
                std::fprintf(stderr, "FAIL 1h first async sample_split_dist_topk_uniform returned false\n");
                return 1;
            }
            // Immediately enqueue a second async call with different counter (NO manual cudaStreamSynchronize!)
            pa.counter = 107u;
            if (!split_head.sample_split_dist_topk_uniform(d_split_logits, T_async, d_hist, kHistLen, pa, d_dist_out, cs)) {
                std::fprintf(stderr, "FAIL 1h second async sample_split_dist_topk_uniform returned false\n");
                return 1;
            }
            // Immediately unload() WITHOUT manual cudaStreamSynchronize(cs) — unload() must drain ev_dist_host_done_ & peer_stream_ first!
            split_head.unload();
            CK(cudaStreamSynchronize(cs));
            std::vector<int32_t> h_async_out((size_t) T_async, -1);
            CK(cudaMemcpy(h_async_out.data(), d_dist_out, (size_t) T_async * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T_async; ++t) {
                if (h_async_out[(size_t) t] < 0 || h_async_out[(size_t) t] >= kNOut) {
                    std::fprintf(stderr, "FAIL 1h async unload out[%d]=%d out of range\n", t, h_async_out[(size_t) t]);
                    return 1;
                }
            }
        }

        CK(cudaFree(d_ref_weights));
        CK(cudaFree(d_mixed));
        CK(cudaFree(d_xq));
        CK(cudaFree(d_xil));
        CK(cudaFree(d_ref_logits));
        CK(cudaFree(d_split_logits));
        CK(cudaFree(d_bias));
        CK(cudaFree(d_arg_scratch));
        CK(cudaFree(d_ref_out));
        CK(cudaFree(d_dist_out));
        CK(cudaFree(d_graph_out));
        CK(cudaFree(d_hist));
        CK(cudaFree(d_split_nf));
        CK(cudaFree(d_dist_topk));
        CK(cudaFree(d_ref_topk));
    }

    // =========================================================================
    // Part 2: Exact Qwen4 vocab scale (248,320 = 124,160 + 124,160 -> 31 + 31 = 62 <= 64 blocks)
    // Dual-buffer FP32 test for T = 8, 12, 16 with cross-seam ties, single-half dominance, & penalties
    // =========================================================================
    {
        constexpr int kFullVocab = 248320;
        constexpr int kHalf0 = 124160;
        constexpr int kHalf1 = kFullVocab - kHalf0;
        constexpr int kMaxT = 16;
        constexpr int kHistLen = 32;

        std::vector<float> h_full((size_t) kMaxT * kFullVocab);
        std::vector<float> h_half0((size_t) kMaxT * kHalf0);
        std::vector<float> h_half1((size_t) kMaxT * kHalf1);
        uint32_t rng = 0xfeedfaceu;
        for (int t = 0; t < kMaxT; ++t) {
            float* rf = h_full.data() + (size_t) t * kFullVocab;
            for (int v = 0; v < kFullVocab; ++v) {
                rf[v] = ((float) (xorshift32(rng) % 4001u) - 2000.0f) * 0.002f;  // [-4.0, +4.0]
            }
            if (t % 4 == 0) {
                // Adversarial cross-seam exact tie: 124159 (half 0) MUST beat 124160 (half 1)!
                rf[kHalf0 - 1] = 9.5f;
                rf[kHalf0] = 9.5f;
                rf[kHalf0 - 2] = 9.25f;
                rf[kHalf0 + 1] = 9.25f;
            } else if (t % 4 == 1) {
                // All top-64 strictly inside half 0
                for (int i = 0; i < 64; ++i) rf[100 + i * 19] = 10.0f - (float) i * 0.01f;
            } else if (t % 4 == 2) {
                // All top-64 strictly inside half 1 (including final partial block [247040..248320))
                for (int i = 0; i < 64; ++i) rf[kFullVocab - 1 - i * 17] = 10.0f - (float) i * 0.01f;
            } else {
                // Interleaved across both halves with ties
                for (int i = 0; i < 32; ++i) {
                    const float val = 9.0f - (float) i * 0.02f;
                    rf[500 + i * 31] = val;
                    rf[kHalf0 + 500 + i * 31] = val;
                }
            }
            std::memcpy(h_half0.data() + (size_t) t * kHalf0, rf, (size_t) kHalf0 * sizeof(float));
            std::memcpy(h_half1.data() + (size_t) t * kHalf1, rf + kHalf0, (size_t) kHalf1 * sizeof(float));
        }

        std::vector<int32_t> h_hist((size_t) kMaxT * kHistLen, -1);
        for (int t = 0; t < kMaxT; ++t) {
            int32_t* hr = h_hist.data() + (size_t) t * kHistLen;
            hr[kHistLen - 1] = kHalf0 - 1;
            hr[kHistLen - 2] = kHalf0;
            hr[kHistLen - 3] = kHalf0;
            hr[kHistLen - 4] = kFullVocab - 1;
            hr[kHistLen - 5] = 100;
        }

        float *d_full = nullptr, *d_half0 = nullptr, *d_half1 = nullptr;
        int32_t *d_hist0 = nullptr, *d_hist1 = nullptr;
        int32_t *d_ref_out = nullptr, *d_dist_out = nullptr;
        int2 *d_cand0 = nullptr, *d_cand1 = nullptr, *d_ref_topk = nullptr, *d_dist_topk = nullptr;
        strata::kernels::SamplerSlotRow *d_rows0 = nullptr, *d_rows1 = nullptr;
        CK(cudaMalloc((void**) &d_full, h_full.size() * sizeof(float)));
        CK(cudaMalloc((void**) &d_half0, h_half0.size() * sizeof(float)));
        CK(cudaMalloc((void**) &d_half1, h_half1.size() * sizeof(float)));
        CK(cudaMalloc((void**) &d_hist0, h_hist.size() * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_hist1, h_hist.size() * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_ref_out, (size_t) kMaxT * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_dist_out, (size_t) kMaxT * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_cand0, (size_t) kMaxT * 31u * 64u * sizeof(int2)));
        CK(cudaMalloc((void**) &d_cand1, (size_t) kMaxT * 31u * 64u * sizeof(int2)));
        CK(cudaMalloc((void**) &d_ref_topk, (size_t) kMaxT * 64u * sizeof(int2)));
        CK(cudaMalloc((void**) &d_dist_topk, (size_t) kMaxT * 64u * sizeof(int2)));
        CK(cudaMalloc((void**) &d_rows0, (size_t) kMaxT * sizeof(strata::kernels::SamplerSlotRow)));
        CK(cudaMalloc((void**) &d_rows1, (size_t) kMaxT * sizeof(strata::kernels::SamplerSlotRow)));
        CK(cudaMemcpy(d_full, h_full.data(), h_full.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_half0, h_half0.data(), h_half0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_half1, h_half1.data(), h_half1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hist0, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hist1, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int T : {8, 12, 16}) {
            std::vector<strata::kernels::SamplerSlotRow> r0((size_t) T), r1((size_t) T);
            for (int t = 0; t < T; ++t) {
                r0[(size_t) t].logits_row = t;
                r0[(size_t) t].out_idx = t;
                auto& p = r0[(size_t) t].params;
                p.seed = 20261221ull + (uint64_t) t * 37ull;
                p.counter = 5000ull + (uint64_t) t;
                p.temperature = 0.7f;
                p.top_k = (t % 3 == 0) ? 0 : ((t % 3 == 1) ? 20 : 64);
                p.top_p = (t % 2 == 0) ? 0.95f : 0.85f;
                p.min_p = (t % 4 == 0) ? 0.05f : 0.0f;
                p.min_keep = 1;
                p.gumbel = (t % 5 == 0);
                if (t % 2 == 0) {
                    p.penalty_last_n = 16;
                    p.penalty_repeat = 1.25f;
                    p.penalty_freq = 0.2f;
                    p.penalty_present = 0.1f;
                    r0[(size_t) t].history = d_hist0 + (size_t) t * kHistLen;
                    r0[(size_t) t].history_len = kHistLen;
                }
                r1[(size_t) t] = r0[(size_t) t];
                if (r1[(size_t) t].history != nullptr) {
                    r1[(size_t) t].history = d_hist1 + (size_t) t * kHistLen;
                }
            }
            int nb0 = 0, nb1 = 0, ks = 0;
            if (!strata::kernels::sample_dist_split_supported(kHalf0, kHalf1, r0.data(), T, nb0, nb1, ks, cs) ||
                nb0 != 31 || nb1 != 31 || ks != 64) {
                std::fprintf(stderr, "FAIL Qwen4-248320 T=%d unexpected split geometry nb0=%d nb1=%d ks=%d\n",
                             T, nb0, nb1, ks);
                return 1;
            }
            // Also verify >64 total blocks cleanly returns false
            int bad0 = 0, bad1 = 0, badk = 0;
            if (strata::kernels::sample_dist_split_supported(131073, 131073, r0.data(), T, bad0, bad1, badk, cs)) {
                std::fprintf(stderr, "FAIL nb0+nb1=66>64 should be rejected cleanly\n");
                return 1;
            }

            CK(cudaMemcpyAsync(d_rows0, r0.data(), (size_t) T * sizeof(strata::kernels::SamplerSlotRow),
                               cudaMemcpyHostToDevice, cs));
            CK(cudaMemcpyAsync(d_rows1, r1.data(), (size_t) T * sizeof(strata::kernels::SamplerSlotRow),
                               cudaMemcpyHostToDevice, cs));
            if (!strata::kernels::sample_dist_split_part_slots(d_half0, kHalf0, 0, kFullVocab, d_rows0, T, ks, nb0,
                                                               d_cand0, cs) ||
                !strata::kernels::sample_dist_split_part_slots(d_half1, kHalf1, kHalf0, kFullVocab, d_rows1, T, ks, nb1,
                                                               d_cand1, cs) ||
                !strata::kernels::sample_dist_split_merge_slots(d_cand0, nb0, d_cand1, nb1, ks, kFullVocab, d_rows0, T,
                                                                d_dist_out, cs, d_dist_topk)) {
                std::fprintf(stderr, "FAIL Qwen4-248320 T=%d distributed launch failed\n", T);
                return 1;
            }
            if (!strata::kernels::sample_full_topk_slots_for_test(d_full, kFullVocab, r0.data(), T, ks, d_ref_out,
                                                                  d_ref_topk, cs)) {
                std::fprintf(stderr, "FAIL Qwen4-248320 T=%d full topk reference failed\n", T);
                return 1;
            }
            CK(cudaStreamSynchronize(cs));

            std::vector<int32_t> h_do(T), h_ro(T);
            std::vector<int2> h_dt((size_t) T * (size_t) ks), h_rt((size_t) T * (size_t) ks);
            CK(cudaMemcpy(h_do.data(), d_dist_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_ro.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_dt.data(), d_dist_topk, h_dt.size() * sizeof(int2), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_rt.data(), d_ref_topk, h_rt.size() * sizeof(int2), cudaMemcpyDeviceToHost));
            if (h_do != h_ro || std::memcmp(h_dt.data(), h_rt.data(), h_dt.size() * sizeof(int2)) != 0) {
                std::fprintf(stderr, "FAIL Qwen4-248320 T=%d 0-ULP mismatch vs full materialize_logits\n", T);
                return 1;
            }

            // Verify against production sample_tokens_slots() too!
            if (!strata::kernels::sample_tokens_slots(d_full, kFullVocab, r0.data(), T, d_ref_out, cs)) {
                std::fprintf(stderr, "FAIL Qwen4-248320 T=%d sample_tokens_slots returned false\n", T);
                return 1;
            }
            CK(cudaStreamSynchronize(cs));
            CK(cudaMemcpy(h_ro.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (h_do != h_ro) {
                std::fprintf(stderr, "FAIL Qwen4-248320 T=%d mismatch vs sample_tokens_slots\n", T);
                return 1;
            }
        }

        CK(cudaFree(d_full));
        CK(cudaFree(d_half0));
        CK(cudaFree(d_half1));
        CK(cudaFree(d_hist0));
        CK(cudaFree(d_hist1));
        CK(cudaFree(d_ref_out));
        CK(cudaFree(d_dist_out));
        CK(cudaFree(d_cand0));
        CK(cudaFree(d_cand1));
        CK(cudaFree(d_ref_topk));
        CK(cudaFree(d_dist_topk));
        CK(cudaFree(d_rows0));
        CK(cudaFree(d_rows1));
    }

    CK(cudaStreamDestroy(cs));
    std::printf("PASS: split_head_dist_topk_parity (0-ULP token + top-64, T=1,8,12,16, 248320=31+31, CUDA Graph, fallbacks, logprobs)\n");
    return 0;
}
#else
int main() {
    std::printf("SKIP: split_head_dist_topk_parity (STRATA_Q4_OPT not defined)\n");
    return 77;
}
#endif
