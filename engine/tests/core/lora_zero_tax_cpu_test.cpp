// engine/tests/core/lora_zero_tax_cpu_test.cpp - Host/WSL CPU parity & contract tests for Zero-Tax LoRA & BADMIT fusion.
//
// Compiles cleanly with `g++ -std=c++20 -O2 -Wall -Wextra -Werror` BOTH:
//   - with `-DSTRATA_Q4_OPT -DSTRATA_WITH_LOOP` (q4_lite fast LoRA + target collection active)
//   - without `-DSTRATA_Q4_OPT` (flash_next invariance build)
// Covers:
//   1. Pure-BF16 static merge exact numerical parity vs online FP32 reference (SQNR >= 55 dB, 0 NaNs/Infs)
//      for ssm_alpha/ssm_beta (2048x32), ffn_gate_inp (2048x256), and odd shapes (264x37) at r=8/r=16,
//      plus activation-level parity across odd T={1,7,16,48,257} and S=1..16.
//   2. Separate packed Q8_0 dual-update bitwise GGUF==packed parity & SQNR >= 42 dB.
//   3. Fast r=8 & r=16 online BF16 kernel arithmetic mirror (F32/F16/BF16 activations, M_UNROLL={1,4,8,16},
//      MMA-quantized tmp for r=16 M>=9 & r=8 M>64) across odd T={1,7,16,48,257}, multi-batch S=1..16, odd out_dim=197.
//   4. BADMIT multi-slot cohort concatenation invariance (S=1..16 concatenated Sn rows vs independent per-slot).
//   5. collect_stage_lora_targets() 310/310 (Q3_K_XXS) vs 200/310 (IQ3_XXS) accounting & stage sharding [lb, le),
//      plus flash_next (!STRATA_Q4_OPT) build invariance.
#include "strata/agx/core/lora_promote_q8.hpp"
#include "strata/agx/core/lora_stage_prepare.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/agx/core/peft_lora_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            ++g_failed;                                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));                   \
        }                                                                                          \
    } while (0)

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

struct ErrStats {
    double nmse = 0.0;
    double sqnr_db = 0.0;
    double max_abs = 0.0;
    size_t non_finite = 0;
};

ErrStats compare_rows(const std::vector<float>& ref, const std::vector<float>& got, int rows, int cols, int ld) {
    ErrStats st;
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const size_t idx = (size_t) r * (size_t) ld + (size_t) c;
            const double a = ref[idx];
            const double b = got[idx];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++st.non_finite;
                continue;
            }
            const double d = std::fabs(a - b);
            num += d * d;
            den += a * a;
            if (d > st.max_abs) st.max_abs = d;
        }
    }
    st.nmse = den > 1e-18 ? (num / den) : num;
    st.sqnr_db = -10.0 * std::log10(st.nmse + 1e-30);
    return st;
}

// Exact host mirror of lora_static_merge_bf16_kernel (round-to-nearest-even BF16).
void static_merge_bf16_mirror(std::vector<uint16_t>& bf16_w, const std::vector<float>& a,
                              const std::vector<float>& b_eff, int in_dim, int out_dim, int rank) {
    for (int o = 0; o < out_dim; ++o) {
        for (int k = 0; k < in_dim; ++k) {
            float delta = 0.0f;
            for (int r = 0; r < rank; ++r) {
                delta = std::fmaf(b_eff[(size_t) o * (size_t) rank + (size_t) r],
                                  a[(size_t) r * (size_t) in_dim + (size_t) k], delta);
            }
            float w_new = strata::kernels::f32_from_bf16(bf16_w[(size_t) o * (size_t) in_dim + (size_t) k]) + delta;
            if (!std::isfinite(w_new)) w_new = 0.0f;
            bf16_w[(size_t) o * (size_t) in_dim + (size_t) k] = strata::kernels::bf16_from_f32(w_new);
        }
    }
}

// Exact host mirror of Q8_0 GGUF block quantization + packed layout dual-update.
void pack_q8_0_host_ref(const std::vector<uint8_t>& gguf, std::vector<int8_t>& qs_plane,
                        std::vector<uint16_t>& d_plane, int in_dim, int out_dim) {
    const int nb = in_dim / 32;
    qs_plane.resize((size_t) out_dim * (size_t) in_dim);
    d_plane.resize((size_t) out_dim * (size_t) nb);
    for (int o = 0; o < out_dim; ++o) {
        for (int b = 0; b < nb; ++b) {
            const size_t blk_idx = (size_t) o * (size_t) nb + (size_t) b;
            const uint8_t* src = gguf.data() + blk_idx * 34u;
            uint16_t dh = 0;
            std::memcpy(&dh, src, 2);
            d_plane[blk_idx] = dh;
            for (int j = 0; j < 32; ++j) {
                qs_plane[(size_t) o * (size_t) in_dim + (size_t) b * 32u + (size_t) j] = (int8_t) src[2 + j];
            }
        }
    }
}

void static_merge_q8_dual_mirror(std::vector<uint8_t>& gguf, std::vector<int8_t>& pk_qs,
                                 std::vector<uint16_t>& pk_d, const std::vector<float>& a,
                                 const std::vector<float>& b_eff, int in_dim, int out_dim, int rank) {
    const int nb = in_dim / 32;
    for (int o = 0; o < out_dim; ++o) {
        for (int b = 0; b < nb; ++b) {
            const size_t blk_idx = (size_t) o * (size_t) nb + (size_t) b;
            uint8_t* blk = gguf.data() + blk_idx * 34u;
            uint16_t dh0 = 0;
            std::memcpy(&dh0, blk, 2);
            const float d0 = strata::kernels::f32_from_f16(dh0);
            float w_new[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const int k = b * 32 + j;
                float delta = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    delta = std::fmaf(b_eff[(size_t) o * (size_t) rank + (size_t) r],
                                      a[(size_t) r * (size_t) in_dim + (size_t) k], delta);
                }
                float wn = d0 * (float) (int8_t) blk[2 + j] + delta;
                if (!std::isfinite(wn)) wn = 0.0f;
                w_new[j] = wn;
                amax = std::max(amax, std::fabs(wn));
            }
            const float d_new = std::min(amax * (1.0f / 127.0f), 65504.0f);
            const uint16_t d_h = strata::kernels::f16_from_f32(d_new);
            const float d_stored = strata::kernels::f32_from_f16(d_h);
            const float id = (d_stored > 0.0f) ? (1.0f / d_stored) : 0.0f;
            std::memcpy(blk, &d_h, 2);
            pk_d[blk_idx] = d_h;
            for (int j = 0; j < 32; ++j) {
                int qi = (int) std::lrintf(w_new[j] * id);
                qi = std::clamp(qi, -127, 127);
                blk[2 + j] = (uint8_t) (int8_t) qi;
                pk_qs[(size_t) o * (size_t) in_dim + (size_t) b * 32u + (size_t) j] = (int8_t) qi;
            }
        }
    }
}

enum class CpuActKind { kF32, kF16, kBF16 };

// Exact arithmetic mirror of loop_adapter.cu fast BF16 online LoRA (r=8 and r=16 paths):
//   - A and B_eff are stored in BF16.
//   - For M > 64, A runs in BF16 MMA (inputs rounded to BF16 before FMA).
//   - For r=8: B runs register-only FP32 tmp * BF16 B across ALL M (M_UNROLL=1/4/8/16).
//   - For r=16: M <= 8 runs register-only FP32 tmp * BF16 B; M >= 9 runs BF16 MMA (tmp rounded to BF16).
void fast_online_bf16_lora_mirror(const std::vector<float>& x_f32, int x_ld, CpuActKind act,
                                  const std::vector<float>& a_f32, const std::vector<float>& b_eff_f32,
                                  std::vector<float>& y, int y_ld,
                                  int n_tok, int in_dim, int out_dim, int rank) {
    std::vector<float> a_bf(a_f32.size()), b_bf(b_eff_f32.size());
    for (size_t i = 0; i < a_f32.size(); ++i) a_bf[i] = strata::kernels::f32_from_bf16(strata::kernels::bf16_from_f32(a_f32[i]));
    for (size_t i = 0; i < b_eff_f32.size(); ++i) b_bf[i] = strata::kernels::f32_from_bf16(strata::kernels::bf16_from_f32(b_eff_f32[i]));

    const int kChunk = 256;
    for (int t0 = 0; t0 < n_tok; t0 += kChunk) {
        const int nt = std::min(kChunk, n_tok - t0);
        const bool a_mma = (nt > 64 && in_dim >= 16);
        const bool b_mma = (nt >= 9 && (rank & 15) == 0 && rank != 8);
        std::vector<float> tmp((size_t) nt * (size_t) rank, 0.0f);
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < rank; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < in_dim; ++k) {
                    float xv = x_f32[(size_t) (t0 + t) * (size_t) x_ld + (size_t) k];
                    if (act == CpuActKind::kF16) xv = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(xv));
                    else if (act == CpuActKind::kBF16) xv = strata::kernels::f32_from_bf16(strata::kernels::bf16_from_f32(xv));
                    if (a_mma) xv = strata::kernels::f32_from_bf16(strata::kernels::bf16_from_f32(xv));
                    acc = std::fmaf(xv, a_bf[(size_t) r * (size_t) in_dim + (size_t) k], acc);
                }
                tmp[(size_t) t * (size_t) rank + (size_t) r] = acc;
            }
        }
        for (int t = 0; t < nt; ++t) {
            for (int o = 0; o < out_dim; ++o) {
                float acc = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    float tv = tmp[(size_t) t * (size_t) rank + (size_t) r];
                    if (b_mma) tv = strata::kernels::f32_from_bf16(strata::kernels::bf16_from_f32(tv));
                    acc = std::fmaf(tv, b_bf[(size_t) o * (size_t) rank + (size_t) r], acc);
                }
                y[(size_t) (t0 + t) * (size_t) y_ld + (size_t) o] += acc;
            }
        }
    }
}

void fp64_lora_ref(const std::vector<float>& x_f32, int x_ld, CpuActKind act,
                   const std::vector<float>& a_f32, const std::vector<float>& b_eff_f32,
                   std::vector<float>& y, int y_ld,
                   int n_tok, int in_dim, int out_dim, int rank) {
    std::vector<double> tmp((size_t) n_tok * (size_t) rank, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < rank; ++r) {
            double s = 0.0;
            for (int k = 0; k < in_dim; ++k) {
                float xv = x_f32[(size_t) t * (size_t) x_ld + (size_t) k];
                if (act == CpuActKind::kF16) xv = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(xv));
                else if (act == CpuActKind::kBF16) xv = strata::kernels::f32_from_bf16(strata::kernels::bf16_from_f32(xv));
                s += (double) xv * (double) a_f32[(size_t) r * (size_t) in_dim + (size_t) k];
            }
            tmp[(size_t) t * (size_t) rank + (size_t) r] = s;
        }
        for (int o = 0; o < out_dim; ++o) {
            double s = 0.0;
            for (int r = 0; r < rank; ++r) {
                s += tmp[(size_t) t * (size_t) rank + (size_t) r] * (double) b_eff_f32[(size_t) o * (size_t) rank + (size_t) r];
            }
            y[(size_t) t * (size_t) y_ld + (size_t) o] += (float) s;
        }
    }
}

void test_bf16_static_merge_parity() {
    std::mt19937 rng(20261221);
    struct Shape { const char* name; int in_dim; int out_dim; int rank; float eff_scale; };
    const Shape shapes[] = {
        {"ssm_alpha_r8",    2048,  32,  8, 2.0f},
        {"ssm_beta_r16",    2048,  32, 16, 2.0f},
        {"ffn_gate_inp_r8", 2048, 256,  8, 2.0f},
        {"odd_shape_r8",     264,  37,  8, 2.0f},
    };
    const int test_T[] = {1, 7, 16, 48, 257};

    for (const auto& sh : shapes) {
        const auto w_raw = rand_vec((size_t) sh.out_dim * (size_t) sh.in_dim, rng, 0.5f);
        std::vector<uint16_t> w_bf16(w_raw.size());
        std::vector<float> w_f32(w_raw.size());
        for (size_t i = 0; i < w_raw.size(); ++i) {
            w_bf16[i] = strata::kernels::bf16_from_f32(w_raw[i]);
            w_f32[i] = strata::kernels::f32_from_bf16(w_bf16[i]);
        }
        const auto a = rand_vec((size_t) sh.rank * (size_t) sh.in_dim, rng, 0.025f);
        auto b_eff = rand_vec((size_t) sh.out_dim * (size_t) sh.rank, rng, 0.025f);
        for (float& v : b_eff) v *= sh.eff_scale;

        std::vector<uint16_t> w_merged_bf16 = w_bf16;
        static_merge_bf16_mirror(w_merged_bf16, a, b_eff, sh.in_dim, sh.out_dim, sh.rank);

        std::vector<float> w_ref((size_t) sh.out_dim * (size_t) sh.in_dim);
        std::vector<float> w_got(w_merged_bf16.size());
        for (int o = 0; o < sh.out_dim; ++o) {
            for (int k = 0; k < sh.in_dim; ++k) {
                double d = 0.0;
                for (int r = 0; r < sh.rank; ++r) {
                    d += (double) b_eff[(size_t) o * sh.rank + r] * (double) a[(size_t) r * sh.in_dim + k];
                }
                w_ref[(size_t) o * sh.in_dim + k] = (float) ((double) w_f32[(size_t) o * sh.in_dim + k] + d);
                w_got[(size_t) o * sh.in_dim + k] = strata::kernels::f32_from_bf16(w_merged_bf16[(size_t) o * sh.in_dim + k]);
            }
        }
        const auto w_es = compare_rows(w_ref, w_got, sh.out_dim, sh.in_dim, sh.in_dim);
        CHECK(w_es.non_finite == 0, "BF16 static merge produced non-finite weight");
        CHECK(w_es.sqnr_db >= 55.0, "BF16 static merge weight SQNR < 55 dB");
        for (size_t i = 0; i < w_ref.size(); ++i) {
            const uint16_t expected_u16 = strata::kernels::bf16_from_f32(w_ref[i]);
            // Exact FP32->BF16 RNE rounding matches within <= 1 ULP of FP64 reference (FMA order difference <= 1 ULP).
            const int diff_ulp = std::abs((int) w_merged_bf16[i] - (int) expected_u16);
            if (diff_ulp > 1 && std::fabs(w_ref[i]) > 1e-6f) {
                CHECK(false, "BF16 static merge weight exceeded 1 BF16 ULP vs FP64 reference");
                break;
            }
        }

        // Activation-level parity: W_merged @ x vs W_orig @ x + s * B @ (A @ x) across odd T!
        if (sh.out_dim <= 37) {
            double agg_num = 0.0, agg_den = 0.0;
            for (int T : test_T) {
                const auto x = rand_vec((size_t) T * (size_t) sh.in_dim, rng, 1.0f);
                std::vector<float> y_online((size_t) T * (size_t) sh.out_dim, 0.0f);
                std::vector<float> y_merged((size_t) T * (size_t) sh.out_dim, 0.0f);
                for (int t = 0; t < T; ++t) {
                    for (int o = 0; o < sh.out_dim; ++o) {
                        double so = 0.0, sm = 0.0;
                        for (int k = 0; k < sh.in_dim; ++k) {
                            const double xv = (double) x[(size_t) t * sh.in_dim + k];
                            so += xv * (double) w_f32[(size_t) o * sh.in_dim + k];
                            sm += xv * (double) w_got[(size_t) o * sh.in_dim + k];
                        }
                        y_online[(size_t) t * sh.out_dim + o] = (float) so;
                        y_merged[(size_t) t * sh.out_dim + o] = (float) sm;
                    }
                }
                fp64_lora_ref(x, sh.in_dim, CpuActKind::kF32, a, b_eff, y_online, sh.out_dim,
                              T, sh.in_dim, sh.out_dim, sh.rank);
                for (size_t i = 0; i < y_online.size(); ++i) {
                    const double d = (double) y_merged[i] - (double) y_online[i];
                    agg_num += d * d;
                    agg_den += (double) y_online[i] * (double) y_online[i];
                }
                const auto y_es = compare_rows(y_online, y_merged, T, sh.out_dim, sh.out_dim);
                CHECK(y_es.non_finite == 0, "BF16 static merge activation produced non-finite output");
                // BF16 theoretical SQNR is ~56.6 dB; small draws (T=1 -> 32 outputs) have chi2_32 spread ~+-1.5 dB.
                CHECK(y_es.sqnr_db >= (T >= 16 ? 55.0 : 52.0), "BF16 static merge activation SQNR below bound");
            }
            const double agg_sqnr = -10.0 * std::log10((agg_num / std::max(agg_den, 1e-18)) + 1e-30);
            CHECK(agg_sqnr >= 55.0, "BF16 static merge aggregate activation SQNR < 55 dB");
        }
    }

    // Non-finite guard check: NaN/Inf delta must clamp cleanly to 0.0f (0 NaNs in output).
    {
        std::vector<uint16_t> w_bf(4, strata::kernels::bf16_from_f32(1.0f));
        std::vector<float> a = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
        std::vector<float> b = {1.0f, 1.0f};
        static_merge_bf16_mirror(w_bf, a, b, 2, 2, 1);
        for (uint16_t u : w_bf) {
            const float v = strata::kernels::f32_from_bf16(u);
            CHECK(std::isfinite(v) && v == 0.0f, "BF16 non-finite guard failed to clamp to 0.0f");
        }
    }
}

void test_packed_q8_dual_update_parity() {
    std::mt19937 rng(777);
    const int in_dim = 512, out_dim = 64, rank = 8;
    const auto w_f32 = rand_vec((size_t) out_dim * (size_t) in_dim, rng, 0.5f);
    const int nb = in_dim / 32;
    std::vector<uint8_t> gguf((size_t) out_dim * (size_t) nb * 34u);
    std::vector<float> w_deq0((size_t) out_dim * (size_t) in_dim);
    for (int o = 0; o < out_dim; ++o) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w_f32[(size_t) o * in_dim + b * 32 + j]));
            const uint16_t dh = strata::kernels::f16_from_f32(amax / 127.0f);
            const float ds = strata::kernels::f32_from_f16(dh);
            const float id = ds > 0.0f ? 1.0f / ds : 0.0f;
            uint8_t* dst = gguf.data() + ((size_t) o * nb + b) * 34u;
            std::memcpy(dst, &dh, 2);
            for (int j = 0; j < 32; ++j) {
                const int qi = std::clamp((int) std::lrintf(w_f32[(size_t) o * in_dim + b * 32 + j] * id), -127, 127);
                dst[2 + j] = (uint8_t) (int8_t) qi;
                w_deq0[(size_t) o * in_dim + b * 32 + j] = ds * (float) qi;
            }
        }
    }
    std::vector<int8_t> pk_qs;
    std::vector<uint16_t> pk_d;
    pack_q8_0_host_ref(gguf, pk_qs, pk_d, in_dim, out_dim);

    const auto a = rand_vec((size_t) rank * in_dim, rng, 0.05f);
    const auto b_eff = rand_vec((size_t) out_dim * rank, rng, 0.05f);
    static_merge_q8_dual_mirror(gguf, pk_qs, pk_d, a, b_eff, in_dim, out_dim, rank);

    // Bitwise equality between dual-updated packed planes and re-packing the merged GGUF blocks!
    std::vector<int8_t> ref_qs;
    std::vector<uint16_t> ref_d;
    pack_q8_0_host_ref(gguf, ref_qs, ref_d, in_dim, out_dim);
    CHECK(pk_qs == ref_qs, "packed Q8_0 qs plane mismatch vs merged GGUF blocks");
    CHECK(pk_d == ref_d, "packed Q8_0 d plane mismatch vs merged GGUF blocks");

    // SQNR check vs FP32 exact W_deq0 + B_eff @ A
    std::vector<float> ref_w(w_deq0.size()), got_w(w_deq0.size());
    for (int o = 0; o < out_dim; ++o) {
        for (int b = 0; b < nb; ++b) {
            const float ds = strata::kernels::f32_from_f16(pk_d[(size_t) o * nb + b]);
            for (int j = 0; j < 32; ++j) {
                const int k = b * 32 + j;
                double d = 0.0;
                for (int r = 0; r < rank; ++r) d += (double) b_eff[(size_t) o * rank + r] * (double) a[(size_t) r * in_dim + k];
                ref_w[(size_t) o * in_dim + k] = (float) ((double) w_deq0[(size_t) o * in_dim + k] + d);
                got_w[(size_t) o * in_dim + k] = ds * (float) pk_qs[(size_t) o * in_dim + k];
            }
        }
    }
    const auto es = compare_rows(ref_w, got_w, out_dim, in_dim, in_dim);
    CHECK(es.non_finite == 0, "packed Q8_0 dual-update produced non-finite value");
    CHECK(es.sqnr_db >= 42.0, "packed Q8_0 dual-update SQNR < 42 dB");
}

void test_fast_r8_r16_online_and_badmit_cohort_parity() {
    std::mt19937 rng(4242);
    const int in_dim = 256;
    const int out_dim = 197;  // odd non-multiple of 64/128/256!
    const int x_ld = in_dim + 16;
    const int y_ld = out_dim + 11;
    const int T_list[] = {1, 7, 16, 48, 257};
    const CpuActKind acts[] = {CpuActKind::kF32, CpuActKind::kF16, CpuActKind::kBF16};

    for (int rank : {8, 16}) {
        const auto a = rand_vec((size_t) rank * in_dim, rng, 0.08f);
        auto b_eff = rand_vec((size_t) out_dim * rank, rng, 0.08f);
        for (float& v : b_eff) v *= 2.0f;

        // 1. Odd T sweep across F32, F16, and BF16 activation inputs
        for (int T : T_list) {
            const auto x = rand_vec((size_t) T * (size_t) x_ld, rng, 1.0f);
            const auto y0 = rand_vec((size_t) T * (size_t) y_ld, rng, 0.5f);
            for (CpuActKind act : acts) {
                auto ref = y0;
                auto got = y0;
                fp64_lora_ref(x, x_ld, act, a, b_eff, ref, y_ld, T, in_dim, out_dim, rank);
                fast_online_bf16_lora_mirror(x, x_ld, act, a, b_eff, got, y_ld, T, in_dim, out_dim, rank);
                const auto es = compare_rows(ref, got, T, out_dim, y_ld);
                CHECK(es.non_finite == 0, "fast online LoRA produced non-finite value");
                CHECK(es.nmse < 5e-5, "fast online LoRA NMSE >= 5e-5");
            }
        }

        // 2. Multi-batch S=1..16 decode parity & BADMIT concatenated Sn vs per-slot invariance
        for (int S = 1; S <= 16; ++S) {
            const auto x = rand_vec((size_t) S * (size_t) x_ld, rng, 1.0f);
            const auto y0 = rand_vec((size_t) S * (size_t) y_ld, rng, 0.5f);
            auto y_batched = y0;
            fast_online_bf16_lora_mirror(x, x_ld, CpuActKind::kF32, a, b_eff, y_batched, y_ld, S, in_dim, out_dim, rank);
            auto ref = y0;
            fp64_lora_ref(x, x_ld, CpuActKind::kF32, a, b_eff, ref, y_ld, S, in_dim, out_dim, rank);
            const auto es = compare_rows(ref, y_batched, S, out_dim, y_ld);
            CHECK(es.non_finite == 0 && es.nmse < 5e-5, "multi-batch S=1..16 LoRA parity failed");

            // Per-slot independent run (S <= 16 never crosses M > 64 A-MMA switch; r=8 also never crosses B-MMA!)
            if (rank == 8) {
                auto y_per_slot = y0;
                for (int s = 0; s < S; ++s) {
                    std::vector<float> xs(x.begin() + (ptrdiff_t) ((size_t) s * x_ld),
                                          x.begin() + (ptrdiff_t) ((size_t) (s + 1) * x_ld));
                    std::vector<float> ys(y_per_slot.begin() + (ptrdiff_t) ((size_t) s * y_ld),
                                          y_per_slot.begin() + (ptrdiff_t) ((size_t) (s + 1) * y_ld));
                    fast_online_bf16_lora_mirror(xs, x_ld, CpuActKind::kF32, a, b_eff, ys, y_ld, 1, in_dim, out_dim, rank);
                    std::copy(ys.begin(), ys.end(), y_per_slot.begin() + (ptrdiff_t) ((size_t) s * y_ld));
                }
                CHECK(y_batched == y_per_slot, "BADMIT r=8 batched Sn rows drifted from per-slot execution!");
            }
        }
    }
}

void test_stage_target_collection_and_invariance() {
#if defined(STRATA_Q4_OPT) && defined(STRATA_WITH_LOOP) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    using strata::core::WeightKind;
    using strata::core::WeightRef;
    using strata::kernels::LoopTarget;

    auto build_mock_trunk40 = [](bool all_q8) {
        std::map<std::string, WeightRef> tbl;
        uintptr_t fake_addr = 0x100000;
        auto add_q = [&](const std::string& name, int n_in, int n_out, int native_type, bool has_bf16_src) {
            WeightRef w{};
            w.ne0 = n_in;
            w.ne1 = n_out;
            w.elements = (int64_t) n_in * n_out;
            w.native_type = native_type;
            w.native_data = reinterpret_cast<const void*>(fake_addr);
            fake_addr += 0x1000;
            w.native_bytes = (native_type == 8) ? ((uint64_t) n_out * ((uint64_t) n_in / 32u) * 34u) : 1024u;
            if (has_bf16_src) {
                w.kind = WeightKind::Bf16InF32;
                w.code_bits = 0;
                w.resident = true;
                w.data = reinterpret_cast<const void*>(fake_addr);
                w.bytes = (uint64_t) n_in * (uint64_t) n_out * 2u;
                fake_addr += 0x1000;
            } else {
                w.code_bits = 8;
                w.resident = false;
            }
            tbl[name] = w;
        };
        auto add_bf16 = [&](const std::string& name, int n_in, int n_out) {
            WeightRef w{};
            w.ne0 = n_in;
            w.ne1 = n_out;
            w.elements = (int64_t) n_in * n_out;
            w.kind = WeightKind::Bf16InF32;
            w.code_bits = 0;
            w.resident = true;
            w.data = reinterpret_cast<const void*>(fake_addr);
            w.bytes = (uint64_t) n_in * (uint64_t) n_out * 2u;
            fake_addr += 0x1000;
            tbl[name] = w;
        };

        for (int l = 0; l < 40; ++l) {
            const std::string p = "blk." + std::to_string(l);
            const bool is_qsa = ((l % 4) == 3);
            const int dense_t = all_q8 ? 8 : 12;  // Q8_0 on Q3_K_XXS vs Q4_K on IQ3_XXS
            add_q(p + ".ffn_gate_shexp.weight", 2048, 512, 8, false);
            add_q(p + ".ffn_up_shexp.weight",   2048, 512, 8, false);
            add_q(p + ".ffn_down_shexp.weight",  512, 2048, 8, false);
            add_bf16(p + ".ffn_gate_inp.weight", 2048, 256);
            if (!is_qsa) {
                add_q(p + ".attn_qkv.weight",  2048, 8192, dense_t, false);
                add_q(p + ".attn_gate.weight", 2048, 4096, dense_t, false);
                add_q(p + ".ssm_out.weight",   4096, 2048, dense_t, false);
                add_bf16(p + ".ssm_alpha.weight", 2048, 32);
                add_bf16(p + ".ssm_beta.weight",  2048, 32);
            } else {
                add_q(p + ".attn_q.weight",      2048, 8192, dense_t, false);
                add_q(p + ".attn_k.weight",      2048,  512, 8, true);
                add_q(p + ".attn_v.weight",      2048,  512, 8, true);
                add_q(p + ".attn_output.weight", 4096, 2048, dense_t, false);
            }
        }
        return tbl;
    };

    // Q3_K_XXS (all_q8=true): 310 jamesarslan dense targets (250 Q8_0 + 60 BF16 a/b) + 40 ffn_gate_inp = 350 total!
    {
        const auto tbl = build_mock_trunk40(true);
        std::vector<strata::kernels::LoraWeightTargetDesc> descs;
        strata::core::collect_stage_lora_targets(
            [&tbl](const std::string& n) -> const WeightRef* {
                auto it = tbl.find(n);
                return it == tbl.end() ? nullptr : &it->second;
            },
            0, 40, descs);
        int n_q8 = 0, n_bf16_ab = 0, n_bf16_router = 0, n_kv_dual = 0;
        for (const auto& d : descs) {
            if (d.native_q8_data != nullptr) {
                ++n_q8;
                if (d.bf16_data != nullptr && d.bf16_mut_data != nullptr) ++n_kv_dual;
            } else if (d.bf16_mut_data != nullptr) {
                if (d.target == LoopTarget::kGdnA || d.target == LoopTarget::kGdnB) ++n_bf16_ab;
                else if (d.target == LoopTarget::kMoeGate) ++n_bf16_router;
            }
        }
        CHECK(n_q8 == 250, "Q3_K_XXS should collect 250 Q8_0 targets");
        CHECK(n_bf16_ab == 60, "Q3_K_XXS should collect 60 pure-BF16 ssm_alpha/beta targets (310/310 total!)");
        CHECK(n_bf16_router == 40, "Q3_K_XXS should collect 40 pure-BF16 router targets");
        CHECK(n_kv_dual == 20, "attn_k/v should populate both native_q8_data and bf16_data/bf16_mut_data");

        // 4-GPU stage sharding [0,10), [10,20), [20,30), [30,40): disjoint union equals full 350!
        size_t sum_stages = 0;
        for (int s = 0; s < 4; ++s) {
            std::vector<strata::kernels::LoraWeightTargetDesc> sd;
            strata::core::collect_stage_lora_targets(
                [&tbl](const std::string& n) -> const WeightRef* {
                    auto it = tbl.find(n);
                    return it == tbl.end() ? nullptr : &it->second;
                },
                s * 10, (s + 1) * 10, sd);
            for (const auto& d : sd) {
                CHECK(d.layer >= s * 10 && d.layer < (s + 1) * 10, "stage target leaked outside [lb, le)");
            }
            sum_stages += sd.size();
        }
        CHECK(sum_stages == descs.size(), "4-stage sharded target union mismatch");
    }

    // IQ3_XXS (all_q8=false): 140 Q8_0 + 60 pure-BF16 a/b = 200/310 jamesarslan merged, leaving 110 4-6b online!
    {
        const auto tbl = build_mock_trunk40(false);
        std::vector<strata::kernels::LoraWeightTargetDesc> descs;
        strata::core::collect_stage_lora_targets(
            [&tbl](const std::string& n) -> const WeightRef* {
                auto it = tbl.find(n);
                return it == tbl.end() ? nullptr : &it->second;
            },
            0, 40, descs);
        int n_q8 = 0, n_bf16_ab = 0;
        for (const auto& d : descs) {
            if (d.native_q8_data != nullptr) ++n_q8;
            else if (d.target == LoopTarget::kGdnA || d.target == LoopTarget::kGdnB) ++n_bf16_ab;
        }
        CHECK(n_q8 == 140, "IQ3_XXS should collect 140 Q8_0 targets (120 shexp + 20 k/v)");
        CHECK(n_bf16_ab == 60, "IQ3_XXS should collect 60 pure-BF16 ssm_alpha/beta targets (200/310 total!)");
    }
#else
    // flash_next (!STRATA_Q4_OPT) build invariance: LoopAdapter default state is unloaded & zero-overhead.
    strata::kernels::LoopAdapter la{};
    CHECK(!la.loaded() && !la.has_single_pass_lora() && !la.has_any_adapter(),
          "flash_next LoopAdapter default state must be unloaded");
#endif
}

#if defined(STRATA_Q4_OPT) && defined(STRATA_WITH_LOOP) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
void pack_k4_scales(const uint8_t sc[8], const uint8_t m[8], uint8_t out[12]) {
    std::memset(out, 0, 12);
    for (int j = 0; j < 4; ++j) {
        out[j] = (uint8_t) ((sc[j] & 63u) | (((sc[j + 4] >> 4) & 3u) << 6));
        out[j + 4] = (uint8_t) ((m[j] & 63u) | (((m[j + 4] >> 4) & 3u) << 6));
        out[j + 8] = (uint8_t) ((sc[j + 4] & 15u) | ((m[j + 4] & 15u) << 4));
    }
}

std::vector<uint8_t> synth_quant_matrix(int ggml_type, int in_dim, int out_dim, std::mt19937& rng) {
    int be = 0, bb = 0;
    CHECK(strata::core::lora_promote_type_geometry(ggml_type, be, bb), "invalid promote type geometry");
    CHECK((in_dim % be) == 0, "in_dim must be a multiple of block elements");
    const size_t nblk = (size_t) out_dim * (size_t) (in_dim / be);
    std::vector<uint8_t> buf(nblk * (size_t) bb, 0u);
    std::uniform_int_distribution<int> d_sc4(10, 50);
    std::uniform_int_distribution<int> d_nib(0, 15);
    std::uniform_int_distribution<int> d_bit(0, 1);
    std::uniform_int_distribution<int> d_q6(0, 63);
    std::uniform_int_distribution<int> d_sc6(8, 36);
    std::uniform_int_distribution<int> d_iqs(12, 52);

    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* p = buf.data() + b * (size_t) bb;
        if (ggml_type == 12) {  // Q4_K (144 B / 256)
            const uint16_t dh = strata::kernels::f16_from_f32(0.0045f);
            const uint16_t dmh = strata::kernels::f16_from_f32(0.0040f);
            std::memcpy(p, &dh, 2);
            std::memcpy(p + 2, &dmh, 2);
            uint8_t sc[8], m[8];
            for (int j = 0; j < 8; ++j) { sc[j] = (uint8_t) d_sc4(rng); m[j] = (uint8_t) d_sc4(rng); }
            pack_k4_scales(sc, m, p + 4);
            for (int i = 0; i < 128; ++i) p[16 + i] = (uint8_t) (d_nib(rng) | (d_nib(rng) << 4));
        } else if (ggml_type == 13) {  // Q5_K (176 B / 256)
            const uint16_t dh = strata::kernels::f16_from_f32(0.0024f);
            const uint16_t dmh = strata::kernels::f16_from_f32(0.0040f);
            std::memcpy(p, &dh, 2);
            std::memcpy(p + 2, &dmh, 2);
            uint8_t sc[8], m[8];
            for (int j = 0; j < 8; ++j) { sc[j] = (uint8_t) d_sc4(rng); m[j] = (uint8_t) d_sc4(rng); }
            pack_k4_scales(sc, m, p + 4);
            for (int l = 0; l < 32; ++l) {
                uint8_t hb = 0;
                for (int bit = 0; bit < 8; ++bit) hb |= (uint8_t) (d_bit(rng) << bit);
                p[16 + l] = hb;
            }
            for (int i = 0; i < 128; ++i) p[48 + i] = (uint8_t) (d_nib(rng) | (d_nib(rng) << 4));
        } else if (ggml_type == 14) {  // Q6_K (210 B / 256)
            uint8_t* ql = p;
            uint8_t* qh = p + 128;
            int8_t* sc = reinterpret_cast<int8_t*>(p + 192);
            const uint16_t dh = strata::kernels::f16_from_f32(0.00055f);
            std::memcpy(p + 208, &dh, 2);
            for (int i = 0; i < 16; ++i) {
                const int mag = d_sc6(rng);
                sc[i] = (int8_t) (d_bit(rng) ? mag : -mag);
            }
            for (int n = 0; n < 2; ++n) {
                for (int l = 0; l < 32; ++l) {
                    const int q0 = d_q6(rng), q1 = d_q6(rng), q2 = d_q6(rng), q3 = d_q6(rng);
                    ql[64 * n + l] = (uint8_t) ((q0 & 15) | ((q2 & 15) << 4));
                    ql[64 * n + 32 + l] = (uint8_t) ((q1 & 15) | ((q3 & 15) << 4));
                    qh[32 * n + l] = (uint8_t) (((q0 >> 4) & 3) | (((q1 >> 4) & 3) << 2) |
                                                (((q2 >> 4) & 3) << 4) | (((q3 >> 4) & 3) << 6));
                }
            }
        } else if (ggml_type == 23) {  // IQ4_XS (136 B / 256)
            const uint16_t dh = strata::kernels::f16_from_f32(0.00025f);
            std::memcpy(p, &dh, 2);
            uint16_t sh = 0;
            uint8_t sl[4] = {0, 0, 0, 0};
            for (int ib = 0; ib < 8; ++ib) {
                int ls = d_iqs(rng);
                if (ls == 32) ls = 33;  // keep sub-block non-zero
                sl[ib >> 1] |= (uint8_t) ((ls & 15) << (4 * (ib & 1)));
                sh |= (uint16_t) (((ls >> 4) & 3) << (2 * ib));
            }
            std::memcpy(p + 2, &sh, 2);
            std::memcpy(p + 4, sl, 4);
            for (int i = 0; i < 128; ++i) p[8 + i] = (uint8_t) (d_nib(rng) | (d_nib(rng) << 4));
        }
    }
    return buf;
}

void test_promote_q8_host_merge_and_contract() {
    using strata::kernels::LoopTarget;

    // 1. Name parser & type gate checks
    int64_t l_out = -1;
    LoopTarget t_out = LoopTarget::kCount;
    CHECK(strata::core::parse_lora_dense_target("blk.0.attn_qkv.weight", l_out, t_out) &&
              l_out == 0 && t_out == LoopTarget::kGdnQkv, "parse attn_qkv failed");
    CHECK(strata::core::parse_lora_dense_target("blk.29.attn_gate.weight", l_out, t_out) &&
              l_out == 29 && t_out == LoopTarget::kGdnZ, "parse attn_gate failed");
    CHECK(strata::core::parse_lora_dense_target("blk.38.ssm_out.weight", l_out, t_out) &&
              l_out == 38 && t_out == LoopTarget::kGdnOut, "parse ssm_out failed");
    CHECK(strata::core::parse_lora_dense_target("blk.39.attn_q.weight", l_out, t_out) &&
              l_out == 39 && t_out == LoopTarget::kQsaQ, "parse attn_q failed");
    CHECK(strata::core::parse_lora_dense_target("blk.3.attn_output.weight", l_out, t_out) &&
              l_out == 3 && t_out == LoopTarget::kQsaO, "parse attn_output failed");
    CHECK(strata::core::parse_lora_dense_target("blk.15.ffn_down_shexp.weight", l_out, t_out) &&
              l_out == 15 && t_out == LoopTarget::kShDown, "parse ffn_down_shexp failed");
    CHECK(!strata::core::parse_lora_dense_target("blk.0.ssm_alpha.weight", l_out, t_out),
          "pure-BF16 ssm_alpha must not match quantized dense promote parser");
    CHECK(!strata::core::parse_lora_dense_target("blk.1.ple_key.weight", l_out, t_out),
          "ple_key must not match quantized dense promote parser");
    CHECK(!strata::core::parse_lora_dense_target("output.weight", l_out, t_out),
          "output.weight must not match quantized dense promote parser");
    CHECK(strata::core::can_dequant_promote_type(12) && strata::core::can_dequant_promote_type(13) &&
              strata::core::can_dequant_promote_type(14) && strata::core::can_dequant_promote_type(23),
          "Q4_K/Q5_K/Q6_K/IQ4_XS must be promotable");
    CHECK(!strata::core::can_dequant_promote_type(8) && !strata::core::can_dequant_promote_type(30) &&
              !strata::core::can_dequant_promote_type(0),
          "Q8_0/BF16/F32 must not match quantized promote types");

    // 2. Numerical parity across IQ4_XS (23), Q4_K (12), Q5_K (13), Q6_K (14) at [256,256] and [512,512]
    std::mt19937 rng(20261221 + 8);
    const int types[] = {23, 12, 13, 14};
    const int dims[] = {256, 512};
    const int rank = 8;
    const float eff_scale = 2.0f;

    for (int ggml_type : types) {
        int be = 0, bb = 0;
        CHECK(strata::core::lora_promote_type_geometry(ggml_type, be, bb), "geometry lookup failed");
        for (int dim : dims) {
            const int in_dim = dim, out_dim = dim;
            const auto src = synth_quant_matrix(ggml_type, in_dim, out_dim, rng);

            // Dequantize base weight to FP32 to measure ||W|| and scale LoRA so ||D|| / ||W|| ~= 0.005
            std::vector<float> w0((size_t) out_dim * (size_t) in_dim);
            const size_t nblk_row = (size_t) (in_dim / be);
            for (int o = 0; o < out_dim; ++o) {
                for (size_t sb = 0; sb < nblk_row; ++sb) {
                    strata::core::dequant_lora_promote_block(
                        ggml_type,
                        src.data() + ((size_t) o * nblk_row + sb) * (size_t) bb,
                        w0.data() + (size_t) o * (size_t) in_dim + sb * (size_t) be);
                }
            }
            double w_rms2 = 0.0;
            for (float v : w0) w_rms2 += (double) v * (double) v;
            const float w_rms = (float) std::sqrt(w_rms2 / (double) w0.size());
            const float ab_amp = std::sqrt(std::max(1e-6f, 0.005f * w_rms / (eff_scale * std::sqrt((float) rank))));
            const auto a = rand_vec((size_t) rank * (size_t) in_dim, rng, ab_amp * 1.732f);
            auto b_eff = rand_vec((size_t) out_dim * (size_t) rank, rng, ab_amp * 1.732f);
            for (float& v : b_eff) v *= eff_scale;

            const auto q8 = strata::core::q8_0_merge_quantized_host(
                ggml_type, src.data(), in_dim, out_dim, a.data(), b_eff.data(), rank);
            CHECK(q8.size() == (size_t) out_dim * (size_t) (in_dim / 32) * 34u,
                  "promoted Q8_0 byte count mismatch");

            // Dequantize merged Q8_0 and compare against exact FP32 reference W_deq + B_eff @ A
            std::vector<float> w_ref((size_t) out_dim * (size_t) in_dim);
            std::vector<float> w_got((size_t) out_dim * (size_t) in_dim);
            const size_t nb32 = (size_t) (in_dim / 32);
            for (int o = 0; o < out_dim; ++o) {
                for (size_t b = 0; b < nb32; ++b) {
                    strata::dequantize_q8_0(
                        q8.data() + ((size_t) o * nb32 + b) * 34u,
                        w_got.data() + (size_t) o * (size_t) in_dim + b * 32u);
                }
                for (int k = 0; k < in_dim; ++k) {
                    double d = 0.0;
                    for (int r = 0; r < rank; ++r) {
                        d += (double) b_eff[(size_t) o * (size_t) rank + (size_t) r] *
                             (double) a[(size_t) r * (size_t) in_dim + (size_t) k];
                    }
                    w_ref[(size_t) o * (size_t) in_dim + (size_t) k] = (float) ((double) w0[(size_t) o * (size_t) in_dim + (size_t) k] + d);
                }
            }
            const auto w_es = compare_rows(w_ref, w_got, out_dim, in_dim, in_dim);
            CHECK(w_es.non_finite == 0, "promoted Q8_0 weight had non-finite elements");
            CHECK(w_es.sqnr_db >= 42.0, "promoted Q8_0 weight SQNR < 42 dB");
            CHECK(w_es.nmse <= 1.0e-4, "promoted Q8_0 weight NMSE > 1e-4");

            // Activation-level parity Y = X @ W_merged^T vs X @ (W_deq + B_eff @ A)^T (T=16)
            const int T = 16;
            const auto x = rand_vec((size_t) T * (size_t) in_dim, rng, 1.0f);
            std::vector<float> y_ref((size_t) T * (size_t) out_dim, 0.0f);
            std::vector<float> y_got((size_t) T * (size_t) out_dim, 0.0f);
            double max_ref_abs = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int o = 0; o < out_dim; ++o) {
                    double sr = 0.0, sg = 0.0;
                    for (int k = 0; k < in_dim; ++k) {
                        const double xv = (double) x[(size_t) t * (size_t) in_dim + (size_t) k];
                        sr += xv * (double) w_ref[(size_t) o * (size_t) in_dim + (size_t) k];
                        sg += xv * (double) w_got[(size_t) o * (size_t) in_dim + (size_t) k];
                    }
                    y_ref[(size_t) t * (size_t) out_dim + (size_t) o] = (float) sr;
                    y_got[(size_t) t * (size_t) out_dim + (size_t) o] = (float) sg;
                    max_ref_abs = std::max(max_ref_abs, std::fabs(sr));
                }
            }
            const auto y_es = compare_rows(y_ref, y_got, T, out_dim, out_dim);
            const double y_max_rel = y_es.max_abs / std::max(max_ref_abs, 1e-12);
            CHECK(y_es.non_finite == 0, "promoted Q8_0 activation had non-finite elements");
            CHECK(y_es.nmse <= 1.0e-4, "promoted Q8_0 activation Y_NMSE > 1e-4");
            CHECK(y_max_rel <= 1.5e-2, "promoted Q8_0 activation Y_max_rel > 1.5e-2");
        }
    }

    // 3. Non-finite guard check on promoted Q8_0 merge
    {
        const auto src = synth_quant_matrix(12, 256, 4, rng);
        std::vector<float> a_bad(256, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> b_bad(4, 1.0f);
        const auto q8 = strata::core::q8_0_merge_quantized_host(12, src.data(), 256, 4, a_bad.data(), b_bad.data(), 1);
        CHECK(q8.size() == 4u * 8u * 34u, "NaN-guard promoted Q8_0 byte count mismatch");
        float out32[32];
        for (size_t blk = 0; blk < 4u * 8u; ++blk) {
            strata::dequantize_q8_0(q8.data() + blk * 34u, out32);
            for (int j = 0; j < 32; ++j) {
                CHECK(std::isfinite(out32[j]) && out32[j] == 0.0f,
                      "promoted Q8_0 merge failed to clamp NaN/Inf to 0.0f");
            }
        }
    }
}
#endif

}  // namespace

int main() {
    test_bf16_static_merge_parity();
    test_packed_q8_dual_update_parity();
    test_fast_r8_r16_online_and_badmit_cohort_parity();
    test_stage_target_collection_and_invariance();
#if defined(STRATA_Q4_OPT) && defined(STRATA_WITH_LOOP) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    test_promote_q8_host_merge_and_contract();
#endif
    if (g_failed != 0) {
        std::fprintf(stderr, "lora_zero_tax_cpu_test: %d/%d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
#ifdef STRATA_Q4_OPT
    std::printf("lora_zero_tax_cpu_test [STRATA_Q4_OPT=1]: %d/%d checks PASSED\n", g_checks, g_checks);
#else
    std::printf("lora_zero_tax_cpu_test [flash_next / STRATA_Q4_OPT=0]: %d/%d checks PASSED\n", g_checks, g_checks);
#endif
    return 0;
}
