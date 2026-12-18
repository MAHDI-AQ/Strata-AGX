// engine/tests/cuda/attn_gr_head_handoff_parity.cu
// Comprehensive bit-exact parity, graph-node count, VRAM guard, and Cold-L2 ABBA microbenchmark for:
//   1. STRATA_QSA_PROMPT_ATTN_POW2=1  (prompt_attn_q4_f16tc POW2_PAGE=true + <=32 KiB Ozaki SMEM, 3 CTAs/SM)
//   2. STRATA_GR_UP_3CTA=1            (gr_up_q8_3cta_kernel 20,672 B SMEM, 4 CTAs/SM, 0-ULP) + STRATA_GR_DOWN_LOWREG
//   3. STRATA_EMBED_IN_VRAM=1         (NativeEmbed VRAM placement with 1536 MiB guard + graceful mapped-host fallback)
//   4. STRATA_PP4_FUSED_HANDOFF=1     (fused 3-segment PP4 decode handoff + captured doorbell collapse 21 -> 6 nodes)

#include "strata/core/native_head.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace strata::kernels;

#define CUDA_CHECK(expr)                                                                             \
    do {                                                                                             \
        cudaError_t _e = (expr);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,          \
                         cudaGetErrorString(_e));                                                    \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

void set_env_val(const char* k, const char* v) {
    if (v) setenv(k, v, 1);
    else unsetenv(k);
}

uint16_t float_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "block_q4_0 must be 18 bytes");

constexpr uint32_t kCanaryU32 = 0xDEADC0DEu;
constexpr uint16_t kCanaryU16 = 0xCAFEu;

// Helper to write a minimal valid GGUF v3 file with one BF16 tensor `token_embd.weight` [n_embd, n_vocab].
bool write_minimal_embed_gguf(const std::string& path, int64_t n_embd, int64_t n_vocab,
                              const std::vector<uint16_t>& payload) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    auto put_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto put_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    auto put_str = [&](const std::string& s) {
        put_u64(s.size());
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };

    put_u32(0x46554747u);   // "GGUF"
    put_u32(3u);            // version 3
    put_u64(1u);            // n_tensors = 1
    put_u64(1u);            // n_kv = 1

    // KV 0: general.architecture = "strata-embd" (GGUF_TYPE_STRING = 8)
    put_str("general.architecture");
    put_u32(8u);
    put_str("strata-embd");

    // Tensor 0: token_embd.weight, dims=[n_embd, n_vocab], type=30 (BF16), offset=0
    put_str("token_embd.weight");
    put_u32(2u);
    put_u64(static_cast<uint64_t>(n_embd));
    put_u64(static_cast<uint64_t>(n_vocab));
    put_u32(30u);
    put_u64(0u);

    // Align to 32 bytes (default GGUF general.alignment = 32)
    const std::streamoff pos = f.tellp();
    const std::streamoff aligned = (pos + 31) & ~static_cast<std::streamoff>(31);
    for (std::streamoff p = pos; p < aligned; ++p) {
        const char z = 0;
        f.write(&z, 1);
    }
    f.write(reinterpret_cast<const char*>(payload.data()),
            static_cast<std::streamsize>(payload.size() * sizeof(uint16_t)));
    return static_cast<bool>(f);
}

// =============================================================================
// 1. STRATA_QSA_PROMPT_ATTN_POW2=1 bit-exact parity (OZAKI=true & OZAKI=false)
// =============================================================================
int test_qsa_prompt_attn_pow2(cudaStream_t st, bool sanitizer_mode) {
    const char* fast_env = std::getenv("STRATA_QWEN4_PA_F16TC_FAST");
    const bool fast_mode = (fast_env != nullptr && fast_env[0] == '1');
    std::printf("[TEST 1] STRATA_QSA_PROMPT_ATTN_POW2=1 (OZAKI=%s, sanitizer=%d)\n",
                fast_mode ? "false" : "true", sanitizer_mode ? 1 : 0);

    constexpr int64_t n_head = 16;
    constexpr int64_t n_kv = 2;
    constexpr int64_t HD = 256;
    constexpr int64_t row_bytes = 144;
    constexpr int64_t kCanaryElems = 64;

    const std::vector<int64_t> page_sizes = sanitizer_mode
        ? std::vector<int64_t>{4, 16, 6}
        : std::vector<int64_t>{4, 8, 16, 6};
    const std::vector<int64_t> nq_list = sanitizer_mode
        ? std::vector<int64_t>{5, 17}
        : std::vector<int64_t>{1, 5, 17, 64};

    std::mt19937 rng(20261218u + (fast_mode ? 100u : 0u));
    std::uniform_real_distribution<float> dist_q(-1.5f, 1.5f);
    std::uniform_real_distribution<float> dist_d(0.01f, 0.25f);
    std::uniform_int_distribution<int> dist_b(0, 255);

    int checks = 0;
    int fails = 0;

    for (int64_t page_size : page_sizes) {
        const int64_t cap = sanitizer_mode ? 40 : 140;
        const int64_t n_cells = cap;
        const int64_t n_pages = (n_cells + page_size - 1) / page_size;
        const int64_t total_rows = n_pages * n_kv * page_size;

        std::vector<uint8_t> h_kq4(static_cast<size_t>(total_rows * row_bytes));
        std::vector<uint8_t> h_vq4(static_cast<size_t>(total_rows * row_bytes));
        for (int64_t r = 0; r < total_rows; ++r) {
            for (int b = 0; b < 8; ++b) {
                auto* kb = reinterpret_cast<BlockQ4_0*>(h_kq4.data() + r * row_bytes + b * 18);
                auto* vb = reinterpret_cast<BlockQ4_0*>(h_vq4.data() + r * row_bytes + b * 18);
                kb->d = __half_as_ushort(__float2half(dist_d(rng)));
                vb->d = __half_as_ushort(__float2half(dist_d(rng)));
                for (int j = 0; j < 16; ++j) {
                    kb->qs[j] = static_cast<uint8_t>(dist_b(rng));
                    vb->qs[j] = static_cast<uint8_t>(dist_b(rng));
                }
            }
        }
        std::vector<int32_t> h_pt(static_cast<size_t>(n_pages));
        for (int64_t i = 0; i < n_pages; ++i) h_pt[i] = static_cast<int32_t>(i);
        std::shuffle(h_pt.begin(), h_pt.end(), rng);
        if (n_pages >= 4) h_pt[n_pages - 1] = -1;   // test negative page_table entry handling

        uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
        int32_t* d_pt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kq4, h_kq4.size()));
        CUDA_CHECK(cudaMalloc(&d_vq4, h_vq4.size()));
        CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_kq4, h_kq4.data(), h_kq4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vq4, h_vq4.data(), h_vq4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        QsaAttnPools pools{};
        pools.k_q4 = d_kq4;
        pools.v_q4 = d_vq4;
        pools.page_table = d_pt;

        QsaShapes s{};
        s.n_head = n_head;
        s.n_head_kv = n_kv;
        s.head_dim = HD;
        s.page_size = page_size;

        for (int64_t n_q : nq_list) {
            std::vector<float> h_q(static_cast<size_t>(n_q * n_head * HD));
            std::vector<float> h_qf(static_cast<size_t>(n_q * n_head * 2 * HD));
            for (auto& v : h_q) v = dist_q(rng);
            for (int64_t qi = 0; qi < n_q; ++qi) {
                for (int64_t h = 0; h < n_head; ++h) {
                    for (int64_t d = 0; d < HD; ++d) {
                        h_qf[static_cast<size_t>(qi * n_head * 2 * HD + h * 2 * HD + d)] =
                            h_q[static_cast<size_t>(qi * n_head * HD + h * HD + d)];
                        h_qf[static_cast<size_t>(qi * n_head * 2 * HD + h * 2 * HD + HD + d)] = dist_q(rng);
                    }
                }
            }

            // Diverse odd/tail widths including 0, 1, 15, 16, 17, 33, cap, plus negative cells
            const int32_t width_pool[] = {0, 1, 7, 15, 16, 17, 31, 32, 33, static_cast<int32_t>(cap - 1),
                                          static_cast<int32_t>(cap)};
            std::vector<int32_t> h_ids(static_cast<size_t>(n_q * cap), -1);
            std::vector<int32_t> h_steps(static_cast<size_t>(n_q * kStepCount), 0);
            for (int64_t qi = 0; qi < n_q; ++qi) {
                const int32_t w = std::min<int32_t>(width_pool[qi % (sizeof(width_pool) / sizeof(width_pool[0]))],
                                                    static_cast<int32_t>(cap));
                h_steps[static_cast<size_t>(qi * kStepCount + kStepWidth)] = w;
                for (int32_t c = 0; c < w; ++c) {
                    if ((qi + c) % 29 == 0) h_ids[static_cast<size_t>(qi * cap + c)] = -1;
                    else h_ids[static_cast<size_t>(qi * cap + c)] = static_cast<int32_t>((c * 7 + qi * 3) % n_cells);
                }
            }

            float *d_q = nullptr, *d_qf = nullptr;
            int32_t *d_ids = nullptr, *d_steps = nullptr;
            CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_qf, h_qf.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Dual-canary guarded output buffers
            const size_t out_f_elems = static_cast<size_t>(n_q * n_head * HD);
            const int64_t ld16 = n_head * HD;
            float *d_attn_raw = nullptr;
            uint16_t *d_o16_raw = nullptr;
            CUDA_CHECK(cudaMalloc(&d_attn_raw, (out_f_elems + 2 * kCanaryElems) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_o16_raw, (out_f_elems + 2 * kCanaryElems) * sizeof(uint16_t)));

            std::vector<uint32_t> can_f(out_f_elems + 2 * kCanaryElems, kCanaryU32);
            std::vector<uint16_t> can_h(out_f_elems + 2 * kCanaryElems, kCanaryU16);

            // Mode 0: ungated FP32, Mode 1: gated FP16, Mode 2: gated + rot_out FP16
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<uint8_t> ref_bytes, test_bytes;
                for (int arm = 0; arm < 2; ++arm) {
                    set_env_val("STRATA_QSA_PROMPT_ATTN_POW2", arm == 0 ? "0" : "1");
                    if (mode == 0) {
                        CUDA_CHECK(cudaMemcpy(d_attn_raw, can_f.data(), can_f.size() * 4, cudaMemcpyHostToDevice));
                        const bool ok = qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s,
                                                              d_attn_raw + kCanaryElems, n_q, st);
                        CUDA_CHECK(cudaStreamSynchronize(st));
                        if (!ok) {
                            std::fprintf(stderr, "FAIL: qsa_prompt_attn_batch returned false (ps=%lld nq=%lld arm=%d)\n",
                                         (long long) page_size, (long long) n_q, arm);
                            ++fails;
                        }
                        std::vector<uint32_t> got(can_f.size());
                        CUDA_CHECK(cudaMemcpy(got.data(), d_attn_raw, got.size() * 4, cudaMemcpyDeviceToHost));
                        for (int64_t c = 0; c < kCanaryElems; ++c) {
                            if (got[c] != kCanaryU32 || got[kCanaryElems + out_f_elems + c] != kCanaryU32) {
                                std::fprintf(stderr, "FAIL: canary corrupted in ungated mode arm=%d\n", arm);
                                ++fails;
                                break;
                            }
                        }
                        auto& dst = (arm == 0) ? ref_bytes : test_bytes;
                        dst.resize(out_f_elems * 4);
                        std::memcpy(dst.data(), got.data() + kCanaryElems, out_f_elems * 4);
                    } else {
                        CUDA_CHECK(cudaMemcpy(d_o16_raw, can_h.data(), can_h.size() * 2, cudaMemcpyHostToDevice));
                        bool out_bf16 = false;
                        const bool rot = (mode == 2);
                        const bool ok = qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, s, d_qf,
                                                                    d_o16_raw + kCanaryElems, ld16, n_q, st,
                                                                    &out_bf16, rot);
                        CUDA_CHECK(cudaStreamSynchronize(st));
                        if (!ok) {
                            std::fprintf(stderr, "FAIL: qsa_prompt_attn_batch_gated returned false (mode=%d ps=%lld nq=%lld arm=%d)\n",
                                         mode, (long long) page_size, (long long) n_q, arm);
                            ++fails;
                        }
                        std::vector<uint16_t> got(can_h.size());
                        CUDA_CHECK(cudaMemcpy(got.data(), d_o16_raw, got.size() * 2, cudaMemcpyDeviceToHost));
                        for (int64_t c = 0; c < kCanaryElems; ++c) {
                            if (got[c] != kCanaryU16 || got[kCanaryElems + out_f_elems + c] != kCanaryU16) {
                                std::fprintf(stderr, "FAIL: canary corrupted in gated mode=%d arm=%d\n", mode, arm);
                                ++fails;
                                break;
                            }
                        }
                        auto& dst = (arm == 0) ? ref_bytes : test_bytes;
                        dst.resize(out_f_elems * 2);
                        std::memcpy(dst.data(), got.data() + kCanaryElems, out_f_elems * 2);
                    }
                }
                ++checks;
                if (ref_bytes != test_bytes) {
                    std::fprintf(stderr, "FAIL: bit mismatch QSA POW2 (OZAKI=%d mode=%d ps=%lld nq=%lld)\n",
                                 fast_mode ? 0 : 1, mode, (long long) page_size, (long long) n_q);
                    ++fails;
                }
            }
            set_env_val("STRATA_QSA_PROMPT_ATTN_POW2", "0");
            CUDA_CHECK(cudaFree(d_attn_raw));
            CUDA_CHECK(cudaFree(d_o16_raw));
            CUDA_CHECK(cudaFree(d_q));
            CUDA_CHECK(cudaFree(d_qf));
            CUDA_CHECK(cudaFree(d_ids));
            CUDA_CHECK(cudaFree(d_steps));
        }

        CUDA_CHECK(cudaFree(d_kq4));
        CUDA_CHECK(cudaFree(d_vq4));
        CUDA_CHECK(cudaFree(d_pt));
    }

    if (fails == 0) {
        std::printf("[PASS] TEST 1 STRATA_QSA_PROMPT_ATTN_POW2=1 (OZAKI=%s): %d/%d cases 0-ULP bit-exact (memcmp==0, canaries clean)\n",
                    fast_mode ? "false" : "true", checks, checks);
    }
    return fails;
}

// =============================================================================
// 2. STRATA_GR_UP_3CTA=1 + STRATA_GR_DOWN_LOWREG=<1|5> bit-exact 0-ULP parity
// =============================================================================
int test_gr_up_3cta_and_lowreg(cudaStream_t st, bool sanitizer_mode) {
    std::printf("[TEST 2] STRATA_GR_UP_3CTA=1 + STRATA_GR_DOWN_LOWREG (sanitizer=%d)\n", sanitizer_mode ? 1 : 0);
    constexpr int N = 2048;
    constexpr int HC = 4;
    constexpr int LR = 256;
    constexpr int D = N * HC;
    constexpr int MAX_T = kFusedGrWideT;

    if (!fused_gr_supported(N, HC, LR)) {
        std::fprintf(stderr, "FAIL: fused_gr_supported(2048, 4, 256) is false\n");
        return 1;
    }

    std::mt19937 rng(20261219u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<float> h_wn(D);
    for (auto& v : h_wn) v = 0.5f + 0.25f * nd(rng);
    std::vector<uint16_t> h_wd(static_cast<size_t>(LR) * D);
    std::vector<uint16_t> h_wu(static_cast<size_t>(D) * LR);
    std::vector<uint16_t> h_wi(static_cast<size_t>(HC) * D);
    for (auto& v : h_wd) v = float_to_bf16(nd(rng) * 0.2f);
    for (auto& v : h_wu) v = float_to_bf16(nd(rng) * 0.2f);
    for (auto& v : h_wi) v = float_to_bf16(nd(rng) * 0.2f);

    std::vector<float> h_R(static_cast<size_t>(MAX_T) * D);
    std::vector<float> h_bo(static_cast<size_t>(MAX_T) * N);
    std::vector<float> h_inj(static_cast<size_t>(MAX_T) * HC);
    for (auto& v : h_R) v = nd(rng);
    for (auto& v : h_bo) v = nd(rng) * 0.5f;
    for (auto& v : h_inj) v = nd(rng);

    const int64_t nblk_d = static_cast<int64_t>(LR) * (D / 32);
    const int64_t nblk_u = static_cast<int64_t>(D) * (LR / 32);
    const int64_t nblk_i = static_cast<int64_t>(HC) * (D / 32);
    const size_t q8_mixed_bytes = static_cast<size_t>(MAX_T) * (N / 32) * 36;

    float *d_wn = nullptr, *d_R = nullptr, *d_bo = nullptr, *d_inj = nullptr;
    float *d_xn = nullptr, *d_lo = nullptr, *d_rs = nullptr, *d_io = nullptr, *d_mix = nullptr;
    uint16_t *d_wd = nullptr, *d_wu = nullptr, *d_wi = nullptr;
    uint8_t *d_q8d = nullptr, *d_q8u = nullptr, *d_q8i = nullptr, *d_q8m = nullptr;
    unsigned* d_q8_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_wn, h_wn.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_q8_cnt, (N / 32) * sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(d_q8_cnt, 0, (N / 32) * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wi, h_wi.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_q8d, static_cast<size_t>(nblk_d) * 34));
    CUDA_CHECK(cudaMalloc(&d_q8u, static_cast<size_t>(nblk_u) * 34));
    CUDA_CHECK(cudaMalloc(&d_q8i, static_cast<size_t>(nblk_i) * 34));
    CUDA_CHECK(cudaMalloc(&d_R, h_R.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bo, h_bo.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xn, static_cast<size_t>(MAX_T) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_lo, static_cast<size_t>(MAX_T) * LR * 4));
    CUDA_CHECK(cudaMalloc(&d_rs, static_cast<size_t>(MAX_T) * HC * 4));
    CUDA_CHECK(cudaMalloc(&d_io, static_cast<size_t>(MAX_T) * HC * 4));
    CUDA_CHECK(cudaMalloc(&d_mix, static_cast<size_t>(MAX_T) * N * 4));
    CUDA_CHECK(cudaMalloc(&d_q8m, q8_mixed_bytes));

    CUDA_CHECK(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));

    fused_gr_quantize_q8_0(d_wd, d_q8d, nblk_d, st);
    fused_gr_quantize_q8_0(d_wu, d_q8u, nblk_u, st);
    fused_gr_quantize_q8_0(d_wi, d_q8i, nblk_i, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    const std::vector<int> ts = sanitizer_mode
        ? std::vector<int>{1, 2, 4, 5, 7, 8}
        : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8};

    int checks = 0;
    int fails = 0;

    for (int inj_mode = 0; inj_mode < 2; ++inj_mode) {
        for (int apply_mode = 0; apply_mode < 3; ++apply_mode) {
            if (sanitizer_mode && inj_mode == 1 && apply_mode != 2) continue;
            for (int T : ts) {
                std::vector<FusedGrArgs> args(T);
                for (int t = 0; t < T; ++t) {
                    FusedGrArgs a{};
                    a.R = d_R + static_cast<size_t>(t) * D;
                    a.R_out = d_R + static_cast<size_t>(t) * D;
                    a.bo_prev = d_bo + static_cast<size_t>(t) * N;
                    a.inj_prev = d_inj + static_cast<size_t>(t) * HC;
                    a.apply = (apply_mode == 1) || (apply_mode == 2 && (t & 1) == 0);
                    a.w_norm = d_wn;
                    a.w_down = d_wd;
                    a.w_up = d_wu;
                    a.w_inject = (inj_mode == 0) ? d_wi : nullptr;
                    a.q8_down = d_q8d;
                    a.q8_up = d_q8u;
                    a.q8_inject = (inj_mode == 1) ? d_q8i : nullptr;
                    a.eps = 1e-6f;
                    a.lo = d_lo + static_cast<size_t>(t) * LR;
                    a.rs = d_rs + static_cast<size_t>(t) * HC;
                    a.inject_out = d_io + static_cast<size_t>(t) * HC;
                    a.mixed = d_mix + static_cast<size_t>(t) * N;
                    a.q8_mixed = d_q8m + static_cast<size_t>(t) * (N / 32) * 36;
                    a.q8_cnt = (t == 0) ? d_q8_cnt : nullptr;
                    a.q8_ieee = (inj_mode == 1);
                    args[t] = a;
                }

                struct Snap {
                    std::vector<float> R, rs, io, mix;
                    std::vector<uint8_t> q8m;
                };
                auto run_cfg = [&](const char* up_zero, const char* up_3cta, const char* lowreg) -> Snap {
                    set_env_val("STRATA_QWEN4_GR_UP_ZERO_ULP", up_zero);
                    set_env_val("STRATA_GR_UP_3CTA", up_3cta);
                    set_env_val("STRATA_GR_DOWN_LOWREG", lowreg);
                    CUDA_CHECK(cudaMemcpy(d_R, h_R.data(), static_cast<size_t>(T) * D * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemsetAsync(d_rs, 0, static_cast<size_t>(T) * HC * 4, st));
                    CUDA_CHECK(cudaMemsetAsync(d_io, 0, static_cast<size_t>(T) * HC * 4, st));
                    CUDA_CHECK(cudaMemsetAsync(d_mix, 0, static_cast<size_t>(T) * N * 4, st));
                    CUDA_CHECK(cudaMemsetAsync(d_q8m, 0, static_cast<size_t>(T) * (N / 32) * 36, st));
                    const bool q8_done = fused_gr_read_multi(args.data(), T, d_xn, st);
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    if (!q8_done) {
                        std::fprintf(stderr, "FAIL: fused_gr_read_multi returned q8_done=false (T=%d up3=%s)\n",
                                     T, up_3cta);
                        ++fails;
                    }
                    Snap out;
                    out.R.resize(static_cast<size_t>(T) * D);
                    out.rs.resize(static_cast<size_t>(T) * HC);
                    out.io.resize(static_cast<size_t>(T) * HC);
                    out.mix.resize(static_cast<size_t>(T) * N);
                    out.q8m.resize(static_cast<size_t>(T) * (N / 32) * 36);
                    CUDA_CHECK(cudaMemcpy(out.R.data(), d_R, out.R.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(out.rs.data(), d_rs, out.rs.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(out.io.data(), d_io, out.io.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(out.mix.data(), d_mix, out.mix.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(out.q8m.data(), d_q8m, out.q8m.size(), cudaMemcpyDeviceToHost));
                    return out;
                };

                const Snap ref = run_cfg("1", "0", "0");
                const Snap c3 = run_cfg("1", "1", "0");
                const Snap c3_alone = run_cfg("0", "1", "0");
                const Snap c3_low1 = run_cfg("0", "1", "1");
                const Snap c3_low5 = run_cfg("0", "1", "5");

                auto verify_eq = [&](const Snap& got, const char* tag) {
                    ++checks;
                    const bool ok =
                        (std::memcmp(ref.R.data(), got.R.data(), ref.R.size() * 4) == 0) &&
                        (std::memcmp(ref.rs.data(), got.rs.data(), ref.rs.size() * 4) == 0) &&
                        (std::memcmp(ref.io.data(), got.io.data(), ref.io.size() * 4) == 0) &&
                        (std::memcmp(ref.mix.data(), got.mix.data(), ref.mix.size() * 4) == 0) &&
                        (std::memcmp(ref.q8m.data(), got.q8m.data(), ref.q8m.size()) == 0);
                    if (!ok) {
                        std::fprintf(stderr, "FAIL: GR 0-ULP mismatch (%s, T=%d inj=%d apply=%d)\n",
                                     tag, T, inj_mode, apply_mode);
                        ++fails;
                    }
                };
                verify_eq(c3, "UP_3CTA+ZERO_ULP");
                verify_eq(c3_alone, "UP_3CTA_standalone");
                verify_eq(c3_low1, "UP_3CTA+LOWREG=1");
                verify_eq(c3_low5, "UP_3CTA+LOWREG=5");
            }
        }
    }

    set_env_val("STRATA_QWEN4_GR_UP_ZERO_ULP", "0");
    set_env_val("STRATA_GR_UP_3CTA", "0");
    set_env_val("STRATA_GR_DOWN_LOWREG", "0");

    CUDA_CHECK(cudaFree(d_wn)); CUDA_CHECK(cudaFree(d_wd)); CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wi));
    CUDA_CHECK(cudaFree(d_q8d)); CUDA_CHECK(cudaFree(d_q8u)); CUDA_CHECK(cudaFree(d_q8i));
    CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_bo)); CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_xn)); CUDA_CHECK(cudaFree(d_lo)); CUDA_CHECK(cudaFree(d_rs));
    CUDA_CHECK(cudaFree(d_io)); CUDA_CHECK(cudaFree(d_mix)); CUDA_CHECK(cudaFree(d_q8m));
    CUDA_CHECK(cudaFree(d_q8_cnt));

    if (fails == 0) {
        std::printf("[PASS] TEST 2 STRATA_GR_UP_3CTA=1 + LOWREG: %d/%d cases 0-ULP bit-exact (memcmp==0, T=1..8)\n",
                    checks, checks);
    }
    return fails;
}

// =============================================================================
// 3. STRATA_EMBED_IN_VRAM=1 (NativeEmbed VRAM placement + 1536 MiB guard)
// =============================================================================
int test_embed_in_vram(cudaStream_t st, bool sanitizer_mode) {
    std::printf("[TEST 3] STRATA_EMBED_IN_VRAM=1 (1536 MiB guard + bit-exact gather, sanitizer=%d)\n",
                sanitizer_mode ? 1 : 0);
    constexpr int64_t n_embd = 2048;
    constexpr int64_t n_vocab = 4096;   // 16 MiB BF16 table
    const std::string gguf_path = "/tmp/strata_test_embed_" + std::to_string(getpid()) + ".gguf";

    std::mt19937 rng(20261220u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_tbl(static_cast<size_t>(n_embd * n_vocab));
    for (auto& v : h_tbl) v = float_to_bf16(nd(rng));

    if (!write_minimal_embed_gguf(gguf_path, n_embd, n_vocab, h_tbl)) {
        std::fprintf(stderr, "FAIL: could not write test GGUF %s\n", gguf_path.c_str());
        return 1;
    }

    struct CleanupFile {
        std::string p;
        ~CleanupFile() { std::remove(p.c_str()); }
    } cleanup{gguf_path};

    int cur_dev = 0;
    CUDA_CHECK(cudaGetDevice(&cur_dev));
    int fails = 0;

    std::vector<int32_t> h_toks = {0, 1, 17, 1023, 2048, 4095, 77, 3333, 512, 4094};
    if (!sanitizer_mode) {
        for (int i = 0; i < 121; ++i) h_toks.push_back(static_cast<int32_t>(rng() % n_vocab));
    }
    const int64_t n_tok = static_cast<int64_t>(h_toks.size());

    int32_t* d_toks = nullptr;
    float *d_out_dev = nullptr, *d_out_one = nullptr;
    CUDA_CHECK(cudaMalloc(&d_toks, static_cast<size_t>(n_tok) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_dev, static_cast<size_t>(n_tok * n_embd) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_one, static_cast<size_t>(n_embd) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_toks, h_toks.data(), static_cast<size_t>(n_tok) * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Arm A: default mapped host (STRATA_EMBED_IN_VRAM=0, STRATA_EMBED_VRAM=0)
    set_env_val("STRATA_EMBED_VRAM", "0");
    set_env_val("STRATA_EMBED_IN_VRAM", "0");
    strata::core::NativeEmbed emb_host;
    std::string err;
    if (!emb_host.load({gguf_path}, n_embd, n_vocab, err)) {
        std::fprintf(stderr, "FAIL: emb_host.load failed: %s\n", err.c_str());
        ++fails;
    }
    if (emb_host.in_vram()) {
        std::fprintf(stderr, "FAIL: emb_host unexpectedly in_vram() when STRATA_EMBED_IN_VRAM=0\n");
        ++fails;
    }
    emb_host.gather_dev(d_toks, n_tok, d_out_dev, st);
    emb_host.gather_one(4095, d_out_one, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> ref_dev(static_cast<size_t>(n_tok * n_embd));
    std::vector<float> ref_one(static_cast<size_t>(n_embd));
    CUDA_CHECK(cudaMemcpy(ref_dev.data(), d_out_dev, ref_dev.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_one.data(), d_out_one, ref_one.size() * 4, cudaMemcpyDeviceToHost));

    // Arm B: opt-in STRATA_EMBED_IN_VRAM=1 (enforces 1536 MiB free VRAM guard; places in VRAM iff free >= bytes + 1536 MiB)
    size_t pre_free_b = 0, pre_total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&pre_free_b, &pre_total_b));
    const uint64_t tbl_bytes = static_cast<uint64_t>(n_embd * n_vocab) * sizeof(uint16_t);
    constexpr uint64_t kGuardBytes = 1536ULL << 20;
    const bool expect_vram = (pre_free_b >= kGuardBytes) && (pre_free_b - kGuardBytes >= tbl_bytes);

    set_env_val("STRATA_EMBED_IN_VRAM", "1");
    strata::core::NativeEmbed emb_vram;
    if (!emb_vram.load({gguf_path}, n_embd, n_vocab, err)) {
        std::fprintf(stderr, "FAIL: emb_vram.load failed: %s\n", err.c_str());
        ++fails;
    }
    if (expect_vram) {
        if (!emb_vram.in_vram()) {
            std::fprintf(stderr, "FAIL: emb_vram.in_vram() is false despite %llu MiB free\n",
                         (unsigned long long) (pre_free_b >> 20));
            ++fails;
        }
        cudaPointerAttributes attr{};
        CUDA_CHECK(cudaPointerGetAttributes(&attr, emb_vram.device_ptr(cur_dev)));
        if (attr.type != cudaMemoryTypeDevice) {
            std::fprintf(stderr, "FAIL: emb_vram.device_ptr is not cudaMemoryTypeDevice (type=%d)\n", (int) attr.type);
            ++fails;
        }
    } else {
        if (emb_vram.in_vram()) {
            std::fprintf(stderr, "FAIL: emb_vram violated 1536 MiB guard (%llu MiB free)!\n",
                         (unsigned long long) (pre_free_b >> 20));
            ++fails;
        }
        std::printf("  Note: live GPU has %llu MiB free (< %llu + 1536 MiB guard): verified STRATA_EMBED_IN_VRAM=1 graceful mapped-host fallback\n",
                    (unsigned long long) (pre_free_b >> 20), (unsigned long long) (tbl_bytes >> 20));
    }
    CUDA_CHECK(cudaMemsetAsync(d_out_dev, 0, ref_dev.size() * 4, st));
    CUDA_CHECK(cudaMemsetAsync(d_out_one, 0, ref_one.size() * 4, st));
    emb_vram.gather_dev(d_toks, n_tok, d_out_dev, st);
    emb_vram.gather_one(4095, d_out_one, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> got_dev(ref_dev.size()), got_one(ref_one.size());
    CUDA_CHECK(cudaMemcpy(got_dev.data(), d_out_dev, got_dev.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_one.data(), d_out_one, got_one.size() * 4, cudaMemcpyDeviceToHost));
    if (std::memcmp(ref_dev.data(), got_dev.data(), ref_dev.size() * 4) != 0 ||
        std::memcmp(ref_one.data(), got_one.data(), ref_one.size() * 4) != 0) {
        std::fprintf(stderr, "FAIL: emb_vram gather mismatch vs mapped host\n");
        ++fails;
    }

    // Verify STRATA_EMBED_IN_VRAM=1 overrides legacy STRATA_EMBED_VRAM=1 with stricter 1536 MiB guard,
    // and when free VRAM is in [bytes+512MiB, bytes+1536MiB), verify real device-VRAM gather too.
    if (!expect_vram && pre_free_b > tbl_bytes + (512ULL << 20)) {
        set_env_val("STRATA_EMBED_VRAM", "1");
        set_env_val("STRATA_EMBED_IN_VRAM", "1");
        strata::core::NativeEmbed emb_override;
        if (!emb_override.load({gguf_path}, n_embd, n_vocab, err) || emb_override.in_vram()) {
            std::fprintf(stderr, "FAIL: STRATA_EMBED_IN_VRAM=1 did not enforce stricter 1536 MiB guard over STRATA_EMBED_VRAM=1\n");
            ++fails;
        }
        set_env_val("STRATA_EMBED_IN_VRAM", "0");
        strata::core::NativeEmbed emb_legacy_vram;
        if (!emb_legacy_vram.load({gguf_path}, n_embd, n_vocab, err) || !emb_legacy_vram.in_vram()) {
            std::fprintf(stderr, "FAIL: legacy STRATA_EMBED_VRAM=1 did not place in VRAM at %llu MiB free\n",
                         (unsigned long long) (pre_free_b >> 20));
            ++fails;
        } else {
            cudaPointerAttributes attr{};
            CUDA_CHECK(cudaPointerGetAttributes(&attr, emb_legacy_vram.device_ptr(cur_dev)));
            if (attr.type != cudaMemoryTypeDevice) {
                std::fprintf(stderr, "FAIL: emb_legacy_vram not cudaMemoryTypeDevice\n");
                ++fails;
            }
            CUDA_CHECK(cudaMemsetAsync(d_out_dev, 0, ref_dev.size() * 4, st));
            emb_legacy_vram.gather_dev(d_toks, n_tok, d_out_dev, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(got_dev.data(), d_out_dev, got_dev.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(ref_dev.data(), got_dev.data(), ref_dev.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL: VRAM gather mismatch vs mapped host\n");
                ++fails;
            }
        }
        set_env_val("STRATA_EMBED_VRAM", "0");
    }

    // Arm C: 1536 MiB free VRAM guard enforcement via temporary VRAM reservation (when GPU had >1.5 GiB free)
    if (!sanitizer_mode && expect_vram) {
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        constexpr size_t kLeaveBytes = 1024ULL << 20;   // leave ~1.0 GiB < 16 MiB + 1536 MiB guard
        if (free_b > kLeaveBytes + (128ULL << 20)) {
            const size_t hog_b = free_b - kLeaveBytes;
            void* d_hog = nullptr;
            if (cudaMalloc(&d_hog, hog_b) == cudaSuccess) {
                strata::core::NativeEmbed emb_guarded;
                if (!emb_guarded.load({gguf_path}, n_embd, n_vocab, err)) {
                    std::fprintf(stderr, "FAIL: emb_guarded.load failed under 1536 MiB guard: %s\n", err.c_str());
                    ++fails;
                } else if (emb_guarded.in_vram()) {
                    std::fprintf(stderr, "FAIL: emb_guarded placed in VRAM despite free_b < table + 1536 MiB!\n");
                    ++fails;
                } else {
                    CUDA_CHECK(cudaMemsetAsync(d_out_dev, 0, ref_dev.size() * 4, st));
                    emb_guarded.gather_dev(d_toks, n_tok, d_out_dev, st);
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CUDA_CHECK(cudaMemcpy(got_dev.data(), d_out_dev, got_dev.size() * 4, cudaMemcpyDeviceToHost));
                    if (std::memcmp(ref_dev.data(), got_dev.data(), ref_dev.size() * 4) != 0) {
                        std::fprintf(stderr, "FAIL: emb_guarded mapped-host fallback mismatch\n");
                        ++fails;
                    }
                }
                CUDA_CHECK(cudaFree(d_hog));
            } else {
                cudaGetLastError();
            }
        }
    }

    set_env_val("STRATA_EMBED_IN_VRAM", "0");
    CUDA_CHECK(cudaFree(d_toks));
    CUDA_CHECK(cudaFree(d_out_dev));
    CUDA_CHECK(cudaFree(d_out_one));

    if (fails == 0) {
        std::printf("[PASS] TEST 3 STRATA_EMBED_IN_VRAM=1: VRAM device ptr verified, 1536 MiB guard fallback verified, bit-exact gather_dev/gather_one\n");
    }
    return fails;
}

// =============================================================================
// 4. STRATA_PP4_FUSED_HANDOFF=1 (21 -> 6 graph nodes + bit-exact + edge cases)
// =============================================================================
int test_pp4_fused_handoff(cudaStream_t st, bool sanitizer_mode) {
    std::printf("[TEST 4] STRATA_PP4_FUSED_HANDOFF=1 (21 -> 6 graph nodes + replay + edge cases, sanitizer=%d)\n",
                sanitizer_mode ? 1 : 0);
    constexpr int HC = 4;
    constexpr int N = 2048;
    constexpr int T = 8;
    constexpr int64_t HB = (HC + 1) * N + HC;   // 10,244 floats/row
    constexpr int MAX_HBASE = 8;
    constexpr size_t hand_floats = static_cast<size_t>(MAX_HBASE + T) * HB;

    std::mt19937 rng(20261221u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_R0(static_cast<size_t>(T) * HC * N);
    std::vector<float> h_bo0(static_cast<size_t>(T) * N);
    std::vector<float> h_inj0(static_cast<size_t>(T) * HC);
    for (auto& v : h_R0) v = nd(rng);
    for (auto& v : h_bo0) v = nd(rng);
    for (auto& v : h_inj0) v = nd(rng);

    // 4 stages' device buffers + 3 mapped-host handoff buffers + 3 mapped-host doorbell words
    float *d_R[4]{}, *d_bo[4]{}, *d_inj[4]{};
    float *h_hand[3]{}, *d_hand[3]{};
    uint32_t *h_seq[3]{}, *d_seq[3]{};
    for (int s = 0; s < 4; ++s) {
        CUDA_CHECK(cudaMalloc(&d_R[s], h_R0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_bo[s], h_bo0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_inj[s], h_inj0.size() * 4));
    }
    for (int h = 0; h < 3; ++h) {
        CUDA_CHECK(cudaHostAlloc(&h_hand[h], hand_floats * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_hand[h], h_hand[h], 0));
        CUDA_CHECK(cudaHostAlloc(&h_seq[h], 64, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_seq[h], h_seq[h], 0));
    }

    BatchStepMeta* d_meta = nullptr;
    CUDA_CHECK(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));

    auto record_3hop = [&](bool fused, size_t& out_nodes) -> cudaGraphExec_t {
        set_env_val("STRATA_PP4_FUSED_HANDOFF", fused ? "1" : "0");
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        // 3 PP4 hops: hop 0 (stage 0 -> 1), hop 1 (stage 1 -> 2), hop 2 (stage 2 -> 3)
        for (int h = 0; h < 3; ++h) {
            // Stage h egress (3 copies + doorbell = 4 nodes baseline -> 1 node fused)
            copy_mapped_handoff_meta(d_hand[h], d_R[h], HB, 0, (int64_t) HC * N, d_meta, true, st);
            copy_mapped_handoff_meta(d_hand[h], d_bo[h], HB, (int64_t) T * HC * N, (int64_t) N, d_meta, true, st);
            copy_mapped_handoff_meta(d_hand[h], d_inj[h], HB, (int64_t) T * (HC + 1) * N, (int64_t) HC, d_meta, true, st);
            doorbell_ring(d_seq[h], st);
            // Stage h+1 ingress (3 copies = 3 nodes baseline -> 1 node fused)
            copy_mapped_handoff_meta(d_R[h + 1], d_hand[h], HB, 0, (int64_t) HC * N, d_meta, false, st);
            copy_mapped_handoff_meta(d_bo[h + 1], d_hand[h], HB, (int64_t) T * HC * N, (int64_t) N, d_meta, false, st);
            copy_mapped_handoff_meta(d_inj[h + 1], d_hand[h], HB, (int64_t) T * (HC + 1) * N, (int64_t) HC, d_meta, false, st);
        }
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        out_nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &out_nodes));
        cudaGraphExec_t gx = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        return gx;
    };

    int fails = 0;
    size_t nodes_base = 0, nodes_fused = 0;
    cudaGraphExec_t gx_base = record_3hop(false, nodes_base);
    cudaGraphExec_t gx_fused = record_3hop(true, nodes_fused);
    std::printf("  3-hop PP4 graph nodes: baseline=%zu -> fused=%zu (expected 21 -> 6)\n", nodes_base, nodes_fused);
    if (nodes_base != 21 || nodes_fused != 6) {
        std::fprintf(stderr, "FAIL: expected 21 -> 6 graph nodes, got %zu -> %zu\n", nodes_base, nodes_fused);
        ++fails;
    }

    // Replay both graphs across varying (active_S, hbase), including active_S=0!
    const std::vector<std::pair<int, int>> steps = sanitizer_mode
        ? std::vector<std::pair<int, int>>{{1, 0}, {5, 3}, {0, 2}, {8, 1}}
        : std::vector<std::pair<int, int>>{{1, 0}, {3, 2}, {5, 3}, {8, 0}, {0, 4}, {7, 1}, {4, 3}, {8, 2},
                                           {2, 5}, {6, 2}, {1, 7}, {8, 0}, {0, 0}, {5, 1}, {3, 4}, {8, 3}};

    auto run_replays = [&](cudaGraphExec_t gx, std::vector<float>& out_R, std::vector<float>& out_bo,
                           std::vector<float>& out_inj, uint32_t seq_final[3]) {
        CUDA_CHECK(cudaMemcpy(d_R[0], h_R0.data(), h_R0.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bo[0], h_bo0.data(), h_bo0.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj[0], h_inj0.data(), h_inj0.size() * 4, cudaMemcpyHostToDevice));
        for (int s = 1; s < 4; ++s) {
            CUDA_CHECK(cudaMemset(d_R[s], 0, h_R0.size() * 4));
            CUDA_CHECK(cudaMemset(d_bo[s], 0, h_bo0.size() * 4));
            CUDA_CHECK(cudaMemset(d_inj[s], 0, h_inj0.size() * 4));
        }
        for (int h = 0; h < 3; ++h) {
            std::memset(h_hand[h], 0, hand_floats * 4);
            *h_seq[h] = 100u + static_cast<uint32_t>(h * 10);
        }
        for (const auto& [as, hb] : steps) {
            BatchStepMeta meta{};
            meta.active_S = as;
            meta.hbase = hb;
            CUDA_CHECK(cudaMemcpyAsync(d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaGraphLaunch(gx, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        }
        out_R.resize(h_R0.size());
        out_bo.resize(h_bo0.size());
        out_inj.resize(h_inj0.size());
        CUDA_CHECK(cudaMemcpy(out_R.data(), d_R[3], out_R.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_bo.data(), d_bo[3], out_bo.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_inj.data(), d_inj[3], out_inj.size() * 4, cudaMemcpyDeviceToHost));
        for (int h = 0; h < 3; ++h) seq_final[h] = *h_seq[h];
    };

    std::vector<float> rR, rBo, rInj, fR, fBo, fInj;
    uint32_t seq_ref[3]{}, seq_fus[3]{};
    run_replays(gx_base, rR, rBo, rInj, seq_ref);
    run_replays(gx_fused, fR, fBo, fInj, seq_fus);
    if (std::memcmp(rR.data(), fR.data(), rR.size() * 4) != 0 ||
        std::memcmp(rBo.data(), fBo.data(), rBo.size() * 4) != 0 ||
        std::memcmp(rInj.data(), fInj.data(), rInj.size() * 4) != 0) {
        std::fprintf(stderr, "FAIL: 3-hop PP4 fused handoff payload mismatch vs baseline!\n");
        ++fails;
    }
    for (int h = 0; h < 3; ++h) {
        const uint32_t expect = 100u + static_cast<uint32_t>(h * 10) + static_cast<uint32_t>(steps.size());
        if (seq_ref[h] != expect || seq_fus[h] != expect) {
            std::fprintf(stderr, "FAIL: doorbell seq[%d] ref=%u fused=%u expect=%u\n",
                         h, seq_ref[h], seq_fus[h], expect);
            ++fails;
        }
    }

    // Edge case A: Egress inside capture WITHOUT doorbell_ring -> 1 node, bit-exact copy, doorbell untouched
    {
        set_env_val("STRATA_PP4_FUSED_HANDOFF", "1");
        std::memset(h_hand[0], 0, hand_floats * 4);
        *h_seq[0] = 77u;
        BatchStepMeta meta{};
        meta.active_S = 5;
        meta.hbase = 2;
        CUDA_CHECK(cudaMemcpy(d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        copy_mapped_handoff_meta(d_hand[0], d_R[0], HB, 0, (int64_t) HC * N, d_meta, true, st);
        copy_mapped_handoff_meta(d_hand[0], d_bo[0], HB, (int64_t) T * HC * N, (int64_t) N, d_meta, true, st);
        copy_mapped_handoff_meta(d_hand[0], d_inj[0], HB, (int64_t) T * (HC + 1) * N, (int64_t) HC, d_meta, true, st);
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        size_t nn = 0;
        CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &nn));
        cudaGraphExec_t gx = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        CUDA_CHECK(cudaGraphLaunch(gx, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaGraphExecDestroy(gx));
        const size_t base = static_cast<size_t>(meta.hbase) * HB;
        const bool ok = (nn == 1) && (*h_seq[0] == 77u) &&
                        (std::memcmp(h_hand[0] + base, h_R0.data(), static_cast<size_t>(5 * HC * N) * 4) == 0) &&
                        (std::memcmp(h_hand[0] + base + T * HC * N, h_bo0.data(), static_cast<size_t>(5 * N) * 4) == 0) &&
                        (std::memcmp(h_hand[0] + base + T * (HC + 1) * N, h_inj0.data(), static_cast<size_t>(5 * HC) * 4) == 0);
        if (!ok) {
            std::fprintf(stderr, "FAIL: Edge case A (egress without doorbell) nn=%zu seq=%u\n", nn, *h_seq[0]);
            ++fails;
        }
    }

    // Edge case B: Intervening kernel between Call 3 and doorbell_ring -> 3 nodes (no mis-fusion), doorbell still rings!
    {
        set_env_val("STRATA_PP4_FUSED_HANDOFF", "1");
        *h_seq[0] = 55u;
        float* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, 256 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_tmp, 0, 256 * sizeof(float)));
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        copy_mapped_handoff_meta(d_hand[0], d_R[0], HB, 0, (int64_t) HC * N, d_meta, true, st);
        copy_mapped_handoff_meta(d_hand[0], d_bo[0], HB, (int64_t) T * HC * N, (int64_t) N, d_meta, true, st);
        copy_mapped_handoff_meta(d_hand[0], d_inj[0], HB, (int64_t) T * (HC + 1) * N, (int64_t) HC, d_meta, true, st);
        silu_inplace(d_tmp, 256, st);
        doorbell_ring(d_seq[0], st);
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        size_t nn = 0;
        CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &nn));
        cudaGraphExec_t gx = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        CUDA_CHECK(cudaGraphLaunch(gx, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaGraphExecDestroy(gx));
        CUDA_CHECK(cudaFree(d_tmp));
        if (nn != 3 || *h_seq[0] != 56u) {
            std::fprintf(stderr, "FAIL: Edge case B (intervening kernel) nn=%zu seq=%u\n", nn, *h_seq[0]);
            ++fails;
        }
    }

    // Edge case C: Eager non-graph 3-segment + repeated sub_off=0 flush + standalone full-stride copy
    {
        set_env_val("STRATA_PP4_FUSED_HANDOFF", "1");
        std::memset(h_hand[0], 0, hand_floats * 4);
        BatchStepMeta meta{};
        meta.active_S = 3;
        meta.hbase = 1;
        CUDA_CHECK(cudaMemcpy(d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice));
        // Partial Call 0 then restarted fresh Call 0/1/2
        copy_mapped_handoff_meta(d_hand[0], d_R[0], HB, 0, (int64_t) HC * N, d_meta, true, st);
        copy_mapped_handoff_meta(d_hand[0], d_R[0], HB, 0, (int64_t) HC * N, d_meta, true, st);
        copy_mapped_handoff_meta(d_hand[0], d_bo[0], HB, (int64_t) T * HC * N, (int64_t) N, d_meta, true, st);
        copy_mapped_handoff_meta(d_hand[0], d_inj[0], HB, (int64_t) T * (HC + 1) * N, (int64_t) HC, d_meta, true, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const size_t base = static_cast<size_t>(meta.hbase) * HB;
        const bool ok =
            (std::memcmp(h_hand[0] + base, h_R0.data(), static_cast<size_t>(3 * HC * N) * 4) == 0) &&
            (std::memcmp(h_hand[0] + base + T * HC * N, h_bo0.data(), static_cast<size_t>(3 * N) * 4) == 0) &&
            (std::memcmp(h_hand[0] + base + T * (HC + 1) * N, h_inj0.data(), static_cast<size_t>(3 * HC) * 4) == 0);
        if (!ok) {
            std::fprintf(stderr, "FAIL: Edge case C (eager restart) mismatch\n");
            ++fails;
        }
    }

    set_env_val("STRATA_PP4_FUSED_HANDOFF", "0");
    CUDA_CHECK(cudaGraphExecDestroy(gx_base));
    CUDA_CHECK(cudaGraphExecDestroy(gx_fused));
    CUDA_CHECK(cudaFree(d_meta));
    for (int s = 0; s < 4; ++s) {
        CUDA_CHECK(cudaFree(d_R[s])); CUDA_CHECK(cudaFree(d_bo[s])); CUDA_CHECK(cudaFree(d_inj[s]));
    }
    for (int h = 0; h < 3; ++h) {
        CUDA_CHECK(cudaFreeHost(h_hand[h])); CUDA_CHECK(cudaFreeHost(h_seq[h]));
    }

    if (fails == 0) {
        std::printf("[PASS] TEST 4 STRATA_PP4_FUSED_HANDOFF=1: 21->6 nodes verified, %zu replays + edge cases A/B/C 0-ULP bit-exact\n",
                    steps.size());
    }
    return fails;
}

// =============================================================================
// 5. Cold-L2 ABBA microbenchmark on CUDA2 (--bench)
// =============================================================================
void run_cold_l2_abba_bench(cudaStream_t st) {
    std::printf("\n=== COLD-L2 ABBA MICROBENCHMARK (128 MiB L2 flush between arms) ===\n");
    constexpr size_t kFlushBytes = 128ULL << 20;
    uint8_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto measure_abba = [&](auto&& fn_a, auto&& fn_b, int rounds) -> std::pair<double, double> {
        std::vector<double> ta, tb;
        ta.reserve(rounds * 2);
        tb.reserve(rounds * 2);
        auto run_one = [&](auto&& fn) -> double {
            CUDA_CHECK(cudaMemsetAsync(d_flush, 0x5A, kFlushBytes, st));
            CUDA_CHECK(cudaEventRecord(ev0, st));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1, st));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return static_cast<double>(ms) * 1000.0;   // microseconds
        };
        for (int w = 0; w < 3; ++w) { run_one(fn_a); run_one(fn_b); }
        for (int r = 0; r < rounds; ++r) {
            ta.push_back(run_one(fn_a));
            tb.push_back(run_one(fn_b));
            tb.push_back(run_one(fn_b));
            ta.push_back(run_one(fn_a));
        }
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        return {ta[ta.size() / 2], tb[tb.size() / 2]};
    };

    // 5A. fused_gr: gr_up_3cta vs gr_up_zero_ulp AND gr_down_lowreg vs gr_down_fast across T=1..8
    {
        constexpr int N = 2048, HC = 4, LR = 256, D = N * HC, MAX_T = 8;
        const int64_t nblk_d = static_cast<int64_t>(LR) * (D / 32);
        const int64_t nblk_u = static_cast<int64_t>(D) * (LR / 32);
        float *d_wn = nullptr, *d_R = nullptr, *d_bo = nullptr, *d_inj = nullptr;
        float *d_xn = nullptr, *d_lo = nullptr, *d_rs = nullptr, *d_io = nullptr, *d_mix = nullptr;
        uint16_t *d_wi = nullptr;
        uint8_t *d_q8d = nullptr, *d_q8u = nullptr, *d_q8m = nullptr;
        unsigned* d_q8_cnt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wn, D * 4));
        CUDA_CHECK(cudaMalloc(&d_q8_cnt, (N / 32) * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(d_q8_cnt, 0, (N / 32) * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&d_wi, static_cast<size_t>(HC) * D * 2));
        CUDA_CHECK(cudaMalloc(&d_q8d, static_cast<size_t>(nblk_d) * 34));
        CUDA_CHECK(cudaMalloc(&d_q8u, static_cast<size_t>(nblk_u) * 34));
        CUDA_CHECK(cudaMalloc(&d_R, static_cast<size_t>(MAX_T) * D * 4));
        CUDA_CHECK(cudaMalloc(&d_bo, static_cast<size_t>(MAX_T) * N * 4));
        CUDA_CHECK(cudaMalloc(&d_inj, static_cast<size_t>(MAX_T) * HC * 4));
        CUDA_CHECK(cudaMalloc(&d_xn, static_cast<size_t>(MAX_T) * D * 4));
        CUDA_CHECK(cudaMalloc(&d_lo, static_cast<size_t>(MAX_T) * LR * 4));
        CUDA_CHECK(cudaMalloc(&d_rs, static_cast<size_t>(MAX_T) * HC * 4));
        CUDA_CHECK(cudaMalloc(&d_io, static_cast<size_t>(MAX_T) * HC * 4));
        CUDA_CHECK(cudaMalloc(&d_mix, static_cast<size_t>(MAX_T) * N * 4));
        CUDA_CHECK(cudaMalloc(&d_q8m, static_cast<size_t>(MAX_T) * (N / 32) * 36));
        CUDA_CHECK(cudaMemset(d_wn, 0x3f, D * 4));
        CUDA_CHECK(cudaMemset(d_wi, 0x3c, static_cast<size_t>(HC) * D * 2));
        CUDA_CHECK(cudaMemset(d_q8d, 0x11, static_cast<size_t>(nblk_d) * 34));
        CUDA_CHECK(cudaMemset(d_q8u, 0x11, static_cast<size_t>(nblk_u) * 34));
        CUDA_CHECK(cudaMemset(d_R, 0x3e, static_cast<size_t>(MAX_T) * D * 4));
        CUDA_CHECK(cudaMemset(d_bo, 0x3e, static_cast<size_t>(MAX_T) * N * 4));
        CUDA_CHECK(cudaMemset(d_inj, 0x3e, static_cast<size_t>(MAX_T) * HC * 4));

        std::printf("--- fused_gr Cold-L2 ABBA (median us, 12 rounds) ---\n");
        std::printf("  T | Base(fast+up2cta) | +UP_3CTA(4cta) | +LOWREG+UP_3CTA | UP_3CTA delta | LOWREG+3CTA delta\n");
        for (int T = 1; T <= 8; ++T) {
            std::vector<FusedGrArgs> args(T);
            for (int t = 0; t < T; ++t) {
                FusedGrArgs a{};
                a.R = d_R + static_cast<size_t>(t) * D;
                a.R_out = d_R + static_cast<size_t>(t) * D;
                a.bo_prev = d_bo + static_cast<size_t>(t) * N;
                a.inj_prev = d_inj + static_cast<size_t>(t) * HC;
                a.apply = true;
                a.w_norm = d_wn;
                a.w_inject = d_wi;
                a.q8_down = d_q8d;
                a.q8_up = d_q8u;
                a.eps = 1e-6f;
                a.lo = d_lo + static_cast<size_t>(t) * LR;
                a.rs = d_rs + static_cast<size_t>(t) * HC;
                a.inject_out = d_io + static_cast<size_t>(t) * HC;
                a.mixed = d_mix + static_cast<size_t>(t) * N;
                a.q8_mixed = d_q8m + static_cast<size_t>(t) * (N / 32) * 36;
                a.q8_cnt = (t == 0) ? d_q8_cnt : nullptr;
                args[t] = a;
            }
            auto run_base = [&]() {
                set_env_val("STRATA_QWEN4_GR_UP_ZERO_ULP", "1");
                set_env_val("STRATA_GR_UP_3CTA", "0");
                set_env_val("STRATA_GR_DOWN_LOWREG", "0");
                fused_gr_read_multi(args.data(), T, d_xn, st);
            };
            auto run_up3 = [&]() {
                set_env_val("STRATA_QWEN4_GR_UP_ZERO_ULP", "1");
                set_env_val("STRATA_GR_UP_3CTA", "1");
                set_env_val("STRATA_GR_DOWN_LOWREG", "0");
                fused_gr_read_multi(args.data(), T, d_xn, st);
            };
            auto run_both = [&]() {
                set_env_val("STRATA_QWEN4_GR_UP_ZERO_ULP", "1");
                set_env_val("STRATA_GR_UP_3CTA", "1");
                set_env_val("STRATA_GR_DOWN_LOWREG", "1");
                fused_gr_read_multi(args.data(), T, d_xn, st);
            };
            auto [t_base1, t_up3] = measure_abba(run_base, run_up3, 12);
            auto [t_base2, t_both] = measure_abba(run_base, run_both, 12);
            const double t_base = 0.5 * (t_base1 + t_base2);
            std::printf("  %d | %14.2f us | %11.2f us | %12.2f us | %+11.1f%% | %+15.1f%%\n",
                        T, t_base, t_up3, t_both,
                        100.0 * (t_up3 - t_base1) / t_base1,
                        100.0 * (t_both - t_base2) / t_base2);
        }
        set_env_val("STRATA_QWEN4_GR_UP_ZERO_ULP", "0");
        set_env_val("STRATA_GR_UP_3CTA", "0");
        set_env_val("STRATA_GR_DOWN_LOWREG", "0");
        CUDA_CHECK(cudaFree(d_wn)); CUDA_CHECK(cudaFree(d_wi));
        CUDA_CHECK(cudaFree(d_q8d)); CUDA_CHECK(cudaFree(d_q8u));
        CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_bo)); CUDA_CHECK(cudaFree(d_inj));
        CUDA_CHECK(cudaFree(d_xn)); CUDA_CHECK(cudaFree(d_lo)); CUDA_CHECK(cudaFree(d_rs));
        CUDA_CHECK(cudaFree(d_io)); CUDA_CHECK(cudaFree(d_mix)); CUDA_CHECK(cudaFree(d_q8m));
        CUDA_CHECK(cudaFree(d_q8_cnt));
    }

    // 5B. prompt_attn_q4_f16tc Cold-L2 ABBA (n_q=2048, n_cells=2048, page_size=4, GATE+ROT_OUT)
    {
        constexpr int64_t n_head = 16, n_kv = 2, HD = 256, page_size = 4, row_bytes = 144;
        constexpr int64_t n_q = 2048, cap = 2048, n_cells = 2048;
        const int64_t n_pages = n_cells / page_size;
        const int64_t total_rows = n_pages * n_kv * page_size;
        uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
        int32_t *d_pt = nullptr, *d_ids = nullptr, *d_steps = nullptr;
        float *d_q = nullptr, *d_qf = nullptr;
        uint16_t* d_o16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kq4, static_cast<size_t>(total_rows * row_bytes)));
        CUDA_CHECK(cudaMalloc(&d_vq4, static_cast<size_t>(total_rows * row_bytes)));
        CUDA_CHECK(cudaMalloc(&d_pt, static_cast<size_t>(n_pages) * 4));
        CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(n_q * cap) * 4));
        CUDA_CHECK(cudaMalloc(&d_steps, static_cast<size_t>(n_q * kStepCount) * 4));
        CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(n_q * n_head * HD) * 4));
        CUDA_CHECK(cudaMalloc(&d_qf, static_cast<size_t>(n_q * n_head * 2 * HD) * 4));
        CUDA_CHECK(cudaMalloc(&d_o16, static_cast<size_t>(n_q * n_head * HD) * 2));
        CUDA_CHECK(cudaMemset(d_kq4, 0x33, static_cast<size_t>(total_rows * row_bytes)));
        CUDA_CHECK(cudaMemset(d_vq4, 0x33, static_cast<size_t>(total_rows * row_bytes)));
        CUDA_CHECK(cudaMemset(d_q, 0x3d, static_cast<size_t>(n_q * n_head * HD) * 4));
        CUDA_CHECK(cudaMemset(d_qf, 0x3d, static_cast<size_t>(n_q * n_head * 2 * HD) * 4));
        std::vector<int32_t> h_pt(static_cast<size_t>(n_pages));
        for (int64_t i = 0; i < n_pages; ++i) h_pt[i] = static_cast<int32_t>(i);
        std::vector<int32_t> h_ids(static_cast<size_t>(n_q * cap));
        std::vector<int32_t> h_steps(static_cast<size_t>(n_q * kStepCount), 0);
        for (int64_t qi = 0; qi < n_q; ++qi) {
            h_steps[static_cast<size_t>(qi * kStepCount + kStepWidth)] = static_cast<int32_t>(cap);
            for (int64_t c = 0; c < cap; ++c) h_ids[static_cast<size_t>(qi * cap + c)] = static_cast<int32_t>(c);
        }
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice));
        QsaAttnPools pools{};
        pools.k_q4 = d_kq4; pools.v_q4 = d_vq4; pools.page_table = d_pt;
        QsaShapes s{};
        s.n_head = n_head; s.n_head_kv = n_kv; s.head_dim = HD; s.page_size = page_size;
        bool out_bf16 = false;
        auto run_pa0 = [&]() {
            set_env_val("STRATA_QSA_PROMPT_ATTN_POW2", "0");
            qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, s, d_qf, d_o16, n_head * HD, n_q, st,
                                        &out_bf16, true);
        };
        auto run_pa1 = [&]() {
            set_env_val("STRATA_QSA_PROMPT_ATTN_POW2", "1");
            qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, s, d_qf, d_o16, n_head * HD, n_q, st,
                                        &out_bf16, true);
        };
        const char* fast_env = std::getenv("STRATA_QWEN4_PA_F16TC_FAST");
        const bool fast_mode = (fast_env != nullptr && fast_env[0] == '1');
        auto [t0, t1] = measure_abba(run_pa0, run_pa1, 8);
        std::printf("--- prompt_attn_q4_f16tc (OZAKI=%s, n_q=2048, kv=2048, ps=4, GATE+ROT) ---\n",
                    fast_mode ? "false" : "true");
        std::printf("  POW2=0: %.2f us | POW2=1: %.2f us | delta: %+.2f%% (speedup %.3fx)\n",
                    t0, t1, 100.0 * (t1 - t0) / t0, t0 / t1);
        set_env_val("STRATA_QSA_PROMPT_ATTN_POW2", "0");
        CUDA_CHECK(cudaFree(d_kq4)); CUDA_CHECK(cudaFree(d_vq4)); CUDA_CHECK(cudaFree(d_pt));
        CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_steps));
        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_qf)); CUDA_CHECK(cudaFree(d_o16));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_flush));
}

}  // namespace

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool bench_mode = false;
    bool qsa_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        else if (std::strcmp(argv[i], "--bench") == 0) bench_mode = true;
        else if (std::strcmp(argv[i], "--qsa-only") == 0) qsa_only = true;
    }

    // Ensure PA_FP16_TC and gated prompt_attn are enabled with min_nq=1 for parity testing before first static init.
    set_env_val("STRATA_QWEN4_PA_FP16_TC", "1");
    set_env_val("STRATA_QWEN4_PA_FP16_TC_MIN_NQ", "1");
    set_env_val("STRATA_PF_FUSE_GATE_ATTN", "1");

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));

    int fails = 0;
    fails += test_qsa_prompt_attn_pow2(st, sanitizer_mode);
    if (!qsa_only) {
        fails += test_gr_up_3cta_and_lowreg(st, sanitizer_mode);
        fails += test_embed_in_vram(st, sanitizer_mode);
        fails += test_pp4_fused_handoff(st, sanitizer_mode);
    }

    if (fails == 0 && bench_mode) {
        run_cold_l2_abba_bench(st);
    }

    CUDA_CHECK(cudaStreamDestroy(st));
    if (fails != 0) {
        std::fprintf(stderr, "OVERALL FAIL (%d failures)\n", fails);
        return 1;
    }
    std::printf("ALL CHECKS PASSED!\n");
    return 0;
}
