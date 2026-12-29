// src/agx/cuda/agx_split_head_planar_q6k_gpu_test.cu - Standalone GPU 0.0-ULP Parity,
// Sanitizer, Dual-Canary, Odd-Tail, CUDA Graph Replay & Fenced WC Bridge Test Suite for:
//   - In-Place 16-Row Block-Planar Q6_K (hi4/lo2) Exact 2-Pass Screening (+0.00 MiB VRAM)
//   - Fenced Write-Combined Host Payload Bridge + Separate Coherent NON-WC Flags & Watchdog
//
// Clean teardown without device reset; exits 0 iff every check passes memcmp == 0 with intact canaries.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/agx/split_head_planar_q6k.hpp"
#include "strata/agx/split_head_tp_agx.hpp"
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

void fill_random_q6k(std::vector<uint8_t>& buf, int n_in, int rows, std::mt19937& rng, bool zero_weights = false) {
    const int nsb = n_in / 256;
    const size_t n_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nsb);
    buf.assign(n_blocks * 210u, 0u);
    if (zero_weights) return;
    std::uniform_int_distribution<uint32_t> u32(0u, 0xFFFFFFFFu);
    auto* p32 = reinterpret_cast<uint32_t*>(buf.data());
    const size_t n32 = buf.size() / 4u;
    for (size_t i = 0; i < n32; ++i) p32[i] = u32(rng);
    for (size_t i = n32 * 4u; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(u32(rng) & 0xFFu);
    std::uniform_real_distribution<float> sp(0.002f, 0.015f);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + b * 210u;
        const uint16_t d = f32_to_f16_bits(sp(rng) * 0.0015f);
        std::memcpy(p + 208, &d, 2);
    }
}

void quant_q8_1_host(const float* x, int T, int K, std::vector<uint8_t>& xq) {
    const int nb = K / 32;
    xq.assign(static_cast<size_t>(T) * static_cast<size_t>(nb) * 36u, 0u);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            const float* src = x + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(src[j]));
            const float d = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint8_t* dst = xq.data() + (static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 36u;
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

bool test_1_repack_and_gather_roundtrip(cudaStream_t st) {
    std::mt19937 rng(0x11112222u);
    constexpr int kNIn = 2048;
    const size_t row_b = static_cast<size_t>(kNIn / 256) * 210u;
    const int row_cases[] = {15, 16, 17, 64, 1024, 1031};

    for (int rows : row_cases) {
        std::vector<uint8_t> h_aos;
        fill_random_q6k(h_aos, kNIn, rows, rng);
        const size_t bytes = h_aos.size();
        const size_t payload_u32 = (bytes + 3u) / 4u;

        uint32_t* d_w_guard = nullptr;
        uint32_t* d_nf_w = nullptr;
        CK(cudaMalloc(&d_w_guard, (payload_u32 + 2u * kGuardInts) * 4u));
        CK(cudaMalloc(&d_nf_w, sizeof(uint32_t)));
        init_guard(d_w_guard, payload_u32, st);
        void* d_w = d_w_guard + kGuardInts;
        CK(cudaMemcpyAsync(d_w, h_aos.data(), bytes, cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(d_nf_w, 0, sizeof(uint32_t), st));

        if (!split_head_planar_q6k_repack_inplace(d_w, kNIn, rows, d_nf_w, st)) {
            std::fprintf(stderr, "FAIL repack_inplace rows=%d\n", rows);
            return false;
        }
        uint32_t h_nf = 99u;
        CK(cudaMemcpyAsync(&h_nf, d_nf_w, sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (h_nf != 0u || !check_guard(d_w_guard, payload_u32, st)) {
            std::fprintf(stderr, "FAIL repack canary/nf rows=%d nf=%u\n", rows, h_nf);
            return false;
        }

        // Gather ALL rows in shuffled order and verify memcmp == 0 vs original AoS!
        std::vector<int32_t> ids(static_cast<size_t>(rows));
        for (int i = 0; i < rows; ++i) ids[static_cast<size_t>(i)] = rows - 1 - i;
        int32_t* d_ids = nullptr;
        uint32_t* d_out_guard = nullptr;
        CK(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_guard, (payload_u32 + 2u * kGuardInts) * 4u));
        init_guard(d_out_guard, payload_u32, st);
        uint8_t* d_out = reinterpret_cast<uint8_t*>(d_out_guard + kGuardInts);
        CK(cudaMemcpyAsync(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        if (!split_head_planar_q6k_gather_rows(d_w, kNIn, rows, d_ids, rows, d_out, st)) {
            std::fprintf(stderr, "FAIL gather_rows rows=%d\n", rows);
            return false;
        }
        std::vector<uint8_t> h_out(bytes, 0xCCu);
        CK(cudaMemcpyAsync(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (!check_guard(d_out_guard, payload_u32, st)) {
            std::fprintf(stderr, "FAIL gather_rows canary rows=%d\n", rows);
            return false;
        }
        for (int i = 0; i < rows; ++i) {
            const int src_r = ids[static_cast<size_t>(i)];
            if (std::memcmp(h_out.data() + static_cast<size_t>(i) * row_b,
                            h_aos.data() + static_cast<size_t>(src_r) * row_b, row_b) != 0) {
                std::fprintf(stderr, "FAIL gather_rows memcmp mismatch rows=%d i=%d src_r=%d\n", rows, i, src_r);
                return false;
            }
        }
        CK(cudaFree(d_ids));
        CK(cudaFree(d_out_guard));
        CK(cudaFree(d_nf_w));
        CK(cudaFree(d_w_guard));
    }
    std::printf("[PASS] test_1_repack_and_gather_roundtrip (even + odd tails, memcmp == 0, canaries OK)\n");
    return true;
}

bool test_2_materialize_logits_0ulp(cudaStream_t st) {
    std::mt19937 rng(0x33334444u);
    constexpr int kNIn = 2048;
    const int row_cases[] = {1031, 4096};
    const int t_cases[]   = {1, 4, 16, 24};

    for (int rows : row_cases) {
        std::vector<uint8_t> h_aos;
        fill_random_q6k(h_aos, kNIn, rows, rng);
        void* d_aos = nullptr;
        void* d_pln = nullptr;
        uint32_t* d_nf_w = nullptr;
        CK(cudaMalloc(&d_aos, h_aos.size()));
        CK(cudaMalloc(&d_pln, h_aos.size()));
        CK(cudaMalloc(&d_nf_w, sizeof(uint32_t)));
        CK(cudaMemcpyAsync(d_aos, h_aos.data(), h_aos.size(), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_pln, h_aos.data(), h_aos.size(), cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(d_nf_w, 0, sizeof(uint32_t), st));
        if (!split_head_planar_q6k_repack_inplace(d_pln, kNIn, rows, d_nf_w, st)) return false;

        for (int T : t_cases) {
            std::vector<float> h_x(static_cast<size_t>(T) * kNIn);
            std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
            for (float& v : h_x) v = fdist(rng);
            std::vector<uint8_t> h_xq;
            quant_q8_1_host(h_x.data(), T, kNIn, h_xq);

            void* d_xq = nullptr;
            float* d_ref = nullptr;
            float* d_got = nullptr;
            const size_t lbytes = static_cast<size_t>(T) * static_cast<size_t>(rows) * sizeof(float);
            CK(cudaMalloc(&d_xq, h_xq.size()));
            CK(cudaMalloc(&d_ref, lbytes));
            CK(cudaMalloc(&d_got, lbytes));
            CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice, st));

            if (!split_head_bm64_materialize_logits(T_Q6_K, d_aos, d_xq, d_ref, kNIn, rows, T, st) ||
                !split_head_planar_q6k_materialize_logits(d_pln, d_xq, d_got, kNIn, rows, T, st)) {
                std::fprintf(stderr, "FAIL materialize launch rows=%d T=%d\n", rows, T);
                return false;
            }
            std::vector<float> h_ref(static_cast<size_t>(T) * static_cast<size_t>(rows));
            std::vector<float> h_got(static_cast<size_t>(T) * static_cast<size_t>(rows));
            CK(cudaMemcpyAsync(h_ref.data(), d_ref, lbytes, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_got.data(), d_got, lbytes, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));

            if (std::memcmp(h_ref.data(), h_got.data(), lbytes) != 0) {
                float max_diff = 0.0f;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    max_diff = std::max(max_diff, std::abs(h_ref[i] - h_got[i]));
                }
                std::fprintf(stderr, "FAIL materialize 0-ULP mismatch rows=%d T=%d max_diff=%g\n", rows, T, max_diff);
                return false;
            }
            CK(cudaFree(d_xq));
            CK(cudaFree(d_ref));
            CK(cudaFree(d_got));
        }
        CK(cudaFree(d_aos));
        CK(cudaFree(d_pln));
        CK(cudaFree(d_nf_w));
    }
    std::printf("[PASS] test_2_materialize_logits_0ulp (memcmp == 0 vs BM64 exact across odd tails)\n");
    return true;
}

bool test_3_screen_topk64_and_flash16_parity_and_graph(int dev, cudaStream_t st) {
    std::mt19937 rng(0x55556666u);
    constexpr int kNIn = 2048;
    constexpr int kMaxT = 32;
    const int row_cases[] = {4096, 124160};

    for (int rows : row_cases) {
        for (int adv = 0; adv < 2; ++adv) {
            if (rows == 124160 && adv == 1) continue;  // Adversarial zero-weight overflow + NaN on 4096 rows
            std::vector<uint8_t> h_aos;
            fill_random_q6k(h_aos, kNIn, rows, rng, /*zero_weights=*/(adv == 1));
            if (adv == 1) {
                // Inject -0.0f FP16 scales across rows 0..127 (locking -0.0f -> +0.0f canonicalization in Top-64 & Flash16)
                // plus a NaN scale into masked row 17 to prove masked raw-nf survival!
                const uint16_t kNegZero = 0x8000u;
                for (int r = 0; r < std::min(rows, 128); ++r) {
                    for (int sb = 0; sb < (kNIn / 256); ++sb) {
                        std::memcpy(h_aos.data() + (static_cast<size_t>(r) * (kNIn / 256) + sb) * 210u + 208u,
                                    &kNegZero, 2);
                    }
                }
                const uint16_t kNaN = 0x7E01u;
                std::memcpy(h_aos.data() + static_cast<size_t>(17) * (kNIn / 256) * 210u + 208u, &kNaN, 2);
            }

            void* d_aos = nullptr;
            void* d_pln = nullptr;
            CK(cudaMalloc(&d_aos, h_aos.size()));
            CK(cudaMalloc(&d_pln, h_aos.size()));
            CK(cudaMemcpyAsync(d_aos, h_aos.data(), h_aos.size(), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_pln, h_aos.data(), h_aos.size(), cudaMemcpyHostToDevice, st));

            SplitHeadPlanarQ6kScratch sc{};
            if (!split_head_planar_q6k_alloc_scratch(sc, dev, kNIn, rows, kMaxT) ||
                !split_head_planar_q6k_repack_inplace(d_pln, kNIn, rows, sc.d_has_nonfinite_w, st) ||
                !split_head_bm64_topk64_prepare(T_Q6_K, kNIn, rows, kMaxT)) {
                std::fprintf(stderr, "FAIL alloc/repack rows=%d adv=%d\n", rows, adv);
                return false;
            }

            // Prepare penalties + grammar mask (row 0 constrained, row 1 all-masked, rows 2+ unconstrained).
            const uint32_t mask_words = static_cast<uint32_t>((rows + 31) / 32);
            const uint32_t stride_w   = bm64_bitmask_stride_words(rows);
            std::vector<uint32_t> h_slab(static_cast<size_t>(kMaxT) * stride_w, 0u);
            // Row 0: allow scattered tokens (explicitly EXCLUDE row 17 so NaN row is masked!)
            for (int tok = 32; tok < rows; tok += 19) {
                h_slab[static_cast<size_t>(tok >> 5)] |= (1u << (static_cast<uint32_t>(tok) & 31u));
            }
            // Row 1: all-zero mask -> all-masked fallback!

            uint32_t* d_slab = nullptr;
            Topk64GrammarMaskTable* d_gm = nullptr;
            Topk64PenaltyTable* d_pen = nullptr;
            Topk64FlashRowParams* d_fp = nullptr;
            CK(cudaMalloc(&d_slab, h_slab.size() * sizeof(uint32_t)));
            CK(cudaMemcpyAsync(d_slab, h_slab.data(), h_slab.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, st));
            Topk64GrammarMaskTable h_gm{};
            h_gm.mask_words = mask_words;
            pack_bm64_grammar_row_mask(h_gm, 0, Bm64GrammarPhase::kPostThinkMask, d_slab, mask_words);
            pack_bm64_grammar_row_mask(h_gm, 1, Bm64GrammarPhase::kPostThinkMask, d_slab + stride_w, mask_words);
            CK(cudaMalloc(&d_gm, sizeof(Topk64GrammarMaskTable)));
            CK(cudaMemcpyAsync(d_gm, &h_gm, sizeof(Topk64GrammarMaskTable), cudaMemcpyHostToDevice, st));

            Topk64PenaltyTable h_pen{};
            h_pen.active_mask = 1ull;
            h_pen.rows[0].n_entries = 4;
            h_pen.rows[0].penalty_repeat = 1.15f;
            h_pen.rows[0].penalty_freq = 0.25f;
            h_pen.rows[0].penalty_present = 0.1f;
            for (int e = 0; e < 4; ++e) {
                h_pen.rows[0].tok_id[e] = 32 + e * 19;
                h_pen.rows[0].count[e] = static_cast<uint16_t>(e + 1);
            }
            CK(cudaMalloc(&d_pen, sizeof(Topk64PenaltyTable)));
            CK(cudaMemcpyAsync(d_pen, &h_pen, sizeof(Topk64PenaltyTable), cudaMemcpyHostToDevice, st));

            Topk64FlashRowParams h_fp[kMaxT]{};
            for (int t = 0; t < kMaxT; ++t) {
                h_fp[t].seed = 0x123456789ABCDEF0ull;
                h_fp[t].counter = static_cast<uint64_t>(100 + t);
                h_fp[t].domain_salt = kSplitHeadFlashDomainSalt;
                h_fp[t].mode = (t & 1) ? 1u : 0u;
                h_fp[t].inv_temp = (t & 1) ? (1.0f / 0.8f) : 0.0f;
            }
            CK(cudaMalloc(&d_fp, sizeof(h_fp)));
            CK(cudaMemcpyAsync(d_fp, h_fp, sizeof(h_fp), cudaMemcpyHostToDevice, st));

            const int nb = (rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
            void* d_ref_cand = nullptr;
            uint32_t* d_ref_nf = nullptr;
            TpHeadTopk64Packet576B* d_ref_pkt576 = nullptr;
            TpHeadTopk64Packet576B* d_got_pkt576 = nullptr;
            TpHeadFlashPacket16B* d_ref_pkt16 = nullptr;
            TpHeadFlashPacket16B* d_got_pkt16 = nullptr;
            CK(cudaMalloc(&d_ref_cand, static_cast<size_t>(kMaxT) * static_cast<size_t>(nb) * 64u * sizeof(int2)));
            CK(cudaMalloc(&d_ref_nf, static_cast<size_t>(kMaxT) * 16u * sizeof(uint32_t)));
            CK(cudaMalloc(&d_ref_pkt576, static_cast<size_t>(kMaxT) * sizeof(TpHeadTopk64Packet576B)));
            CK(cudaMalloc(&d_got_pkt576, static_cast<size_t>(kMaxT) * sizeof(TpHeadTopk64Packet576B)));
            CK(cudaMalloc(&d_ref_pkt16, static_cast<size_t>(kMaxT) * sizeof(TpHeadFlashPacket16B)));
            CK(cudaMalloc(&d_got_pkt16, static_cast<size_t>(kMaxT) * sizeof(TpHeadFlashPacket16B)));

            const bool quick_san = (std::getenv("STRATA_TEST_QUICK_SAN") != nullptr &&
                                    std::getenv("STRATA_TEST_QUICK_SAN")[0] == '1') ||
                                   (std::getenv("AGX_TEST_QUICK_SAN") != nullptr &&
                                    std::getenv("AGX_TEST_QUICK_SAN")[0] == '1');
            const int t_cases[] = {1, 3, 7, 9, 15, 16, 17, 24};
            for (int T : t_cases) {
                if (rows == 124160 && (quick_san ? !(T == 1 || T == 3) : !(T == 1 || T == 3 || T == 15 || T == 16))) continue;  // Cover odd + 16-row on full shard
                std::vector<float> h_x(static_cast<size_t>(T) * kNIn);
                std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
                for (float& v : h_x) v = fdist(rng);
                std::vector<uint8_t> h_xq;
                quant_q8_1_host(h_x.data(), T, kNIn, h_xq);

                void* d_xq = nullptr;
                CK(cudaMalloc(&d_xq, h_xq.size()));
                CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice, st));

                // Top-64 576B exact parity
                if (!split_head_bm64_topk64_mmvq(T_Q6_K, d_aos, d_xq, d_ref_cand, d_ref_nf, kNIn, rows, 0,
                                                 T, 64, st, rows, d_pen, 0, d_gm) ||
                    !split_head_tp_local_premerge_topk64(d_ref_cand, d_ref_nf, nb, T, rows, d_ref_pkt576, st) ||
                    !split_head_planar_q6k_screen_topk64(d_pln, d_xq, sc, d_got_pkt576, kNIn, rows, 0,
                                                         T, st, rows, d_pen, 0, d_gm)) {
                    std::fprintf(stderr, "FAIL topk64 launch rows=%d adv=%d T=%d\n", rows, adv, T);
                    return false;
                }
                std::vector<TpHeadTopk64Packet576B> h_r576(static_cast<size_t>(T)), h_g576(static_cast<size_t>(T));
                CK(cudaMemcpyAsync(h_r576.data(), d_ref_pkt576, static_cast<size_t>(T) * sizeof(TpHeadTopk64Packet576B), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_g576.data(), d_got_pkt576, static_cast<size_t>(T) * sizeof(TpHeadTopk64Packet576B), cudaMemcpyDeviceToHost, st));

                // FlashSampling 16B exact parity
                if (!split_head_bm64_flash_sample_mmvq(T_Q6_K, d_aos, d_xq, d_ref_pkt16, kNIn, rows, 0,
                                                       T, st, rows, d_fp, 0, d_pen, d_gm) ||
                    !split_head_planar_q6k_screen_flash16(d_pln, d_xq, sc, d_got_pkt16, kNIn, rows, 0,
                                                          T, st, rows, d_fp, 0, d_pen, d_gm)) {
                    std::fprintf(stderr, "FAIL flash16 launch rows=%d adv=%d T=%d\n", rows, adv, T);
                    return false;
                }
                std::vector<TpHeadFlashPacket16B> h_r16(static_cast<size_t>(T)), h_g16(static_cast<size_t>(T));
                CK(cudaMemcpyAsync(h_r16.data(), d_ref_pkt16, static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B), cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_g16.data(), d_got_pkt16, static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));

                if (std::memcmp(h_r576.data(), h_g576.data(), static_cast<size_t>(T) * sizeof(TpHeadTopk64Packet576B)) != 0) {
                    std::fprintf(stderr, "FAIL topk64 memcmp mismatch rows=%d adv=%d T=%d\n", rows, adv, T);
                    return false;
                }
                if (std::memcmp(h_r16.data(), h_g16.data(), static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B)) != 0) {
                    std::fprintf(stderr, "FAIL flash16 memcmp mismatch rows=%d adv=%d T=%d\n", rows, adv, T);
                    return false;
                }
                if (adv == 1) {
                    // Verify masked NaN row 17 STILL triggered nf_flag == 1 on row 0!
                    if (h_g16[0].nf_flag == 0u) {
                        std::fprintf(stderr, "FAIL masked NaN row lost nf_flag in flash16!\n");
                        return false;
                    }
                }

                // CUDA Graph 5x mutating replay test on (rows=4096, adv=0, T=3).
                if (rows == 4096 && adv == 0 && T == 3) {
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                    bool cap_ok = split_head_planar_q6k_screen_flash16(d_pln, d_xq, sc, d_got_pkt16, kNIn, rows, 0,
                                                                       T, st, rows, d_fp, 0, d_pen, d_gm);
                    CK(cudaStreamEndCapture(st, &gr));
                    if (!cap_ok) return false;
                    CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                    for (int rep = 0; rep < 5; ++rep) {
                        for (float& v : h_x) v = fdist(rng);
                        quant_q8_1_host(h_x.data(), T, kNIn, h_xq);
                        CK(cudaMemcpyAsync(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice, st));
                        CK(cudaGraphLaunch(ge, st));
                        if (!split_head_bm64_flash_sample_mmvq(T_Q6_K, d_aos, d_xq, d_ref_pkt16, kNIn, rows, 0,
                                                               T, st, rows, d_fp, 0, d_pen, d_gm)) return false;
                        CK(cudaMemcpyAsync(h_r16.data(), d_ref_pkt16, static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B), cudaMemcpyDeviceToHost, st));
                        CK(cudaMemcpyAsync(h_g16.data(), d_got_pkt16, static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B), cudaMemcpyDeviceToHost, st));
                        CK(cudaStreamSynchronize(st));
                        if (std::memcmp(h_r16.data(), h_g16.data(), static_cast<size_t>(T) * sizeof(TpHeadFlashPacket16B)) != 0) {
                            std::fprintf(stderr, "FAIL CUDA Graph replay %d flash16 memcmp mismatch\n", rep);
                            return false;
                        }
                    }
                    CK(cudaGraphExecDestroy(ge));
                    CK(cudaGraphDestroy(gr));
                }

                CK(cudaFree(d_xq));
            }

            CK(cudaFree(d_ref_cand));
            CK(cudaFree(d_ref_nf));
            CK(cudaFree(d_ref_pkt576));
            CK(cudaFree(d_got_pkt576));
            CK(cudaFree(d_ref_pkt16));
            CK(cudaFree(d_got_pkt16));
            CK(cudaFree(d_slab));
            CK(cudaFree(d_gm));
            CK(cudaFree(d_pen));
            CK(cudaFree(d_fp));
            split_head_planar_q6k_free_scratch(sc);
            CK(cudaFree(d_aos));
            CK(cudaFree(d_pln));
        }
    }
    std::printf("[PASS] test_3_screen_topk64_and_flash16_parity_and_graph (memcmp == 0 + 5x graph replay)\n");
    return true;
}

bool test_4_wc_bridge_graph_replay_and_watchdog(int dev, cudaStream_t st) {
    constexpr size_t kBytes = 16u * 2304u;  // 16 rows of Q8_1
    uint8_t *d_src = nullptr, *d_dst = nullptr;
    void *h_wc = nullptr, *d_wc = nullptr;
    struct alignas(64) TestFlags {
        SplitHeadWcDirFlag dir{};
        alignas(64) uint32_t abort_flag = 0u;
        alignas(64) uint32_t fault_flag = 0u;
    };
    TestFlags *h_fl = nullptr, *d_fl = nullptr;
    uint32_t *d_tx_ep = nullptr, *d_rx_ep = nullptr;

    CK(cudaMalloc(&d_src, kBytes));
    CK(cudaMalloc(&d_dst, kBytes));
    CK(cudaHostAlloc(&h_wc, kBytes, cudaHostAllocWriteCombined | cudaHostAllocPortable | cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_wc, h_wc, 0));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h_fl), sizeof(TestFlags), cudaHostAllocPortable | cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_fl), h_fl, 0));
    std::memset(h_fl, 0, sizeof(TestFlags));
    CK(cudaMalloc(&d_tx_ep, sizeof(uint32_t)));
    CK(cudaMalloc(&d_rx_ep, sizeof(uint32_t)));
    CK(cudaMemsetAsync(d_tx_ep, 0, sizeof(uint32_t), st));
    CK(cudaMemsetAsync(d_rx_ep, 0, sizeof(uint32_t), st));
    CK(cudaStreamSynchronize(st));

    // Capture push -> wait_and_pull into CUDA Graph and execute 8x mutating replays!
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ge = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    bool ok = split_head_wc_push_u4_agx(d_src, d_wc, kBytes, d_tx_ep, &d_fl->dir.seq, nullptr, nullptr, st) &&
              split_head_wc_wait_and_pull_u4_agx(d_wc, d_dst, kBytes, d_rx_ep, &d_fl->dir.seq,
                                                 &d_fl->abort_flag, &d_fl->fault_flag, 2000000000ull, st);
    CK(cudaStreamEndCapture(st, &gr));
    if (!ok) return false;
    CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

    std::vector<uint8_t> h_in(kBytes), h_out(kBytes);
    for (int rep = 0; rep < 8; ++rep) {
        for (size_t i = 0; i < kBytes; ++i) h_in[i] = static_cast<uint8_t>((rep * 37u + i * 13u) & 0xFFu);
        CK(cudaMemcpyAsync(d_src, h_in.data(), kBytes, cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(d_dst, 0xA5, kBytes, st));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaMemcpyAsync(h_out.data(), d_dst, kBytes, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (std::memcmp(h_in.data(), h_out.data(), kBytes) != 0 || h_fl->fault_flag != 0u) {
            std::fprintf(stderr, "FAIL WC bridge graph replay %d memcmp/fault mismatch (fault=%u)\n",
                         rep, h_fl->fault_flag);
            return false;
        }
    }
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(gr));

    // Verify bounded %globaltimer watchdog timeout sets fault_flag == 1 cleanly with zero hang!
    h_fl->fault_flag = 0u;
    h_fl->abort_flag = 0u;
    if (!split_head_wc_wait_and_pull_u4_agx(d_wc, d_dst, kBytes, d_rx_ep, &d_fl->dir.seq,
                                            &d_fl->abort_flag, &d_fl->fault_flag, 2000000ull /*2 ms*/, st)) {
        return false;
    }
    CK(cudaStreamSynchronize(st));
    if (h_fl->fault_flag != 1u) {
        std::fprintf(stderr, "FAIL WC watchdog did not set fault_flag=1\n");
        return false;
    }

    // Verify abort_flag == 1 exits immediately without setting fault_flag!
    h_fl->fault_flag = 0u;
    h_fl->abort_flag = 1u;
    if (!split_head_wc_wait_and_pull_u4_agx(d_wc, d_dst, kBytes, d_rx_ep, &d_fl->dir.seq,
                                            &d_fl->abort_flag, &d_fl->fault_flag, 5000000000ull, st)) {
        return false;
    }
    CK(cudaStreamSynchronize(st));
    if (h_fl->fault_flag != 0u) {
        std::fprintf(stderr, "FAIL WC abort_flag unexpectedly set fault_flag\n");
        return false;
    }

    (void) dev;
    CK(cudaFree(d_tx_ep));
    CK(cudaFree(d_rx_ep));
    CK(cudaFreeHost(h_fl));
    CK(cudaFreeHost(h_wc));
    CK(cudaFree(d_dst));
    CK(cudaFree(d_src));
    std::printf("[PASS] test_4_wc_bridge_graph_replay_and_watchdog (8x graph replay + 2ms watchdog + abort)\n");
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) {
        std::fprintf(stderr, "SKIP: no CUDA GPU available\n");
        return 0;
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    bool ok = true;
    ok = test_1_repack_and_gather_roundtrip(st) && ok;
    ok = test_2_materialize_logits_0ulp(st) && ok;
    ok = test_3_screen_topk64_and_flash16_parity_and_graph(dev, st) && ok;
    ok = test_4_wc_bridge_graph_replay_and_watchdog(dev, st) && ok;

    CK(cudaStreamDestroy(st));
    if (ok) {
        std::printf("agx_split_head_planar_q6k_gpu_test: ALL 4 SUITES PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "agx_split_head_planar_q6k_gpu_test: FAILED\n");
    return 1;
}
