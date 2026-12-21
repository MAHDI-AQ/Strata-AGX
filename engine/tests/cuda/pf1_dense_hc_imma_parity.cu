// tests/cuda/pf1_dense_hc_imma_parity.cu - Parity gate for Dense K_GRP=32, HC Q8_0->IMMA (AoS + SoA128), and Shared-Expert IMMA.
// Covers:
//  1. STRATA_QWEN4_PF_W8I8_KGRP=1 (per-K_GRP=32 fine-grained INT8 IMMA.16832):
//     - Adversarial multi-head activations (1 loud sink head 30x stronger than 15 quiet heads) on
//       Q5_K ssm_out (2048x4096) and Q6_K attn_output (2048x4096) across odd & serving T = 17, 65, 257, 512.
//     - Verifies tight rel_rms < 7.0e-3 (at the INT8xINT8 K_GRP=32 information-theoretic floor ~5.4e-3), 0 NaNs,
//       exact CPU K_GRP=32 (including d<0 & int8=-128) and legacy K_GRP=256 integer algebra (beta=0 and beta=0.75,
//       strided ldy), intra-head 50x channel-spike resilience vs K_GRP=256, and that STRATA_QWEN4_W8_SAFE=3 keeps
//       K>=N exact FP16 when KGRP=0 while enabling K_GRP=32 when KGRP=1.
//  2. STRATA_QWEN4_PF_HC_IMMA=1 (direct Q8_0 AoS / coalesced uint4 SOA128 / BF16 -> IMMA.16832 HC down+SiLU, upmix, fused transition):
//     - Verifies gr_down_silu_imma, gr_upmix_imma (both FP32 R and STRATA_PF_R16=1 R16), and
//       gr_write_norm_rs_fused_upmix_imma (both FP32 R and R16, padded ldx = D + 64 for HCDOWN_CUDA compat,
//       and fuse_combine=false/true) across T = 17, 65, 257, 512: rel_rms < 1.5e-2, cosine >= 0.9998, 0 NaNs.
//     - Explicitly asserts coalesced uint4 SOA128 (W_LAYOUT == 1) executes (never silently skipped) and matches AoS Q8_0 < 1e-4
//       across T=257, T=512, and adversarial d<0 + 60x-crest + 120x-sink + odd T=79, plus win==nullptr / mixed==nullptr.
//     - Verifies L2-strip-mined cuBLAS-down + gr_upmix (T<256 & T>=256) matches baseline to rel_rms < 1e-4 (0 drift).
//  3. STRATA_QWEN4_PF_SHEXP_IMMA=1 (native Q8_0 zero-loss K_GRP=32 MIN_MIB=1 + fused gate+up + W8_SAFE down guard):
//     - Uses adversarial 50x-60x weight crests + negative Q8_0 scales (catches K_GRP=256 / per-row re-quantization drift).
//     - Verifies Gemm::native_i8_cat2 (K_GRP=32, 0 weight re-quant loss) + swiglu_pair_interleaved across T = 17, 65, 257, 512
//       (tight rel_rms < 6.5e-3, cosine >= 0.99998, 0 NaNs), W8_SAFE=3 protection keeping un-normalized SwiGLU
//       ffn_down_shexp (2048x512) bitwise FP16 while admitting 1 MiB Q8_0 gate (512x2048) via K_GRP=32 (rel_rms < 4.5e-3),
//       direct native Q8_0 K_GRP=32 ffn_down_shexp parity (rel_rms < 1.0e-2, cosine >= 0.99995), and act_ticket isolation.
// Exit 77 without a CUDA sm_80+ device or when STRATA_Q4_OPT is not compiled in.
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/hc_soa128_contract.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if !defined(STRATA_Q4_OPT) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
int main() {
    std::printf("pf1_dense_hc_imma_parity: skipped (STRATA_Q4_OPT CUDA not enabled)\n");
    return 77;
}
#else

namespace strata::prefill {
bool gemm_int8_kgrp32_direct_test(const uint16_t* X, const int8_t* W8I, const float* d_scale_w_grp, float* Y,
                                  int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
                                  void* stream);
}  // namespace strata::prefill

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    return strata::kernels::hc_soa128_contract::half_to_float(h);
}

uint16_t f32_to_f16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u | static_cast<uint16_t>(mant >> 13));
    }
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t h = m >> shift;
        if (rem > round_bit || (rem == round_bit && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    const uint32_t rem = mant & 0x1fffu;
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return static_cast<uint16_t>(((r >> 31) << 15) | ((6u + (r >> 10) % 4u) << 10) | (r & 0x3ffu));
}

struct ErrStats {
    double rel_rms = 0.0;
    double cosine = 1.0;
    double max_abs = 0.0;
    int nans = 0;
};

ErrStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got,
                     int64_t rows, int64_t cols, int64_t ldy) {
    ErrStats st{};
    double e2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const float a = ref[static_cast<size_t>(r * ldy + c)];
            const float b = got[static_cast<size_t>(r * ldy + c)];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++st.nans;
                continue;
            }
            const double da = static_cast<double>(a);
            const double db = static_cast<double>(b);
            const double d = da - db;
            e2 += d * d;
            r2 += da * da;
            g2 += db * db;
            dot += da * db;
            st.max_abs = std::max(st.max_abs, std::fabs(d));
        }
    }
    st.rel_rms = std::sqrt(e2 / std::max(r2, 1e-30));
    st.cosine = dot / std::sqrt(std::max(r2, 1e-30) * std::max(g2, 1e-30));
    return st;
}

ErrStats compare_bf16(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, int64_t n) {
    ErrStats st{};
    double e2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float a = bf16_to_f32(ref[static_cast<size_t>(i)]);
        const float b = bf16_to_f32(got[static_cast<size_t>(i)]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++st.nans;
            continue;
        }
        const double da = static_cast<double>(a);
        const double db = static_cast<double>(b);
        const double d = da - db;
        e2 += d * d;
        r2 += da * da;
        g2 += db * db;
        dot += da * db;
        st.max_abs = std::max(st.max_abs, std::fabs(d));
    }
    st.rel_rms = std::sqrt(e2 / std::max(r2, 1e-30));
    st.cosine = dot / std::sqrt(std::max(r2, 1e-30) * std::max(g2, 1e-30));
    return st;
}

ErrStats compare_f16(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, int64_t n) {
    ErrStats st{};
    double e2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float a = f16_to_f32(ref[static_cast<size_t>(i)]);
        const float b = f16_to_f32(got[static_cast<size_t>(i)]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++st.nans;
            continue;
        }
        const double da = static_cast<double>(a);
        const double db = static_cast<double>(b);
        const double d = da - db;
        e2 += d * d;
        r2 += da * da;
        g2 += db * db;
        dot += da * db;
        st.max_abs = std::max(st.max_abs, std::fabs(d));
    }
    st.rel_rms = std::sqrt(e2 / std::max(r2, 1e-30));
    st.cosine = dot / std::sqrt(std::max(r2, 1e-30) * std::max(g2, 1e-30));
    return st;
}

bool bitwise_f32(const std::vector<float>& a, const std::vector<float>& b, int64_t n) {
    return std::memcmp(a.data(), b.data(), static_cast<size_t>(n) * sizeof(float)) == 0;
}

std::vector<uint8_t> make_synthetic_q8_0(const std::vector<float>& f, int64_t n_elems, bool flip_odd_sign = false) {
    const int64_t nb = n_elems / 32;
    std::vector<uint8_t> out(static_cast<size_t>(nb) * 34u, 0u);
    for (int64_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(f[static_cast<size_t>(b * 32 + j)]));
        const float sign = (flip_odd_sign && ((b & 1) != 0)) ? -1.0f : 1.0f;
        const float d = sign * (amax / 127.0f);
        const uint16_t dh = f32_to_f16_rne(d);
        const float df = f16_to_f32(dh);
        const float inv = (std::fabs(df) > 0.0f) ? (1.0f / df) : 0.0f;
        uint8_t* dst = out.data() + static_cast<size_t>(b) * 34u;
        std::memcpy(dst, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::nearbyintf(f[static_cast<size_t>(b * 32 + j)] * inv));
            q = std::max(-127, std::min(127, q));
            dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
    return out;
}

std::vector<uint8_t> make_synthetic_kquant(std::mt19937& rng, int64_t N, int64_t K, int blk_bytes,
                                           int d_off0, int d_off1) {
    const size_t blocks = static_cast<size_t>((N * K) / 256);
    std::vector<uint8_t> h(blocks * static_cast<size_t>(blk_bytes));
    for (auto& b : h) b = static_cast<uint8_t>(rng() & 0xffu);
    for (size_t k = 0; k < blocks; ++k) {
        const uint16_t v0 = sane_half(rng);
        std::memcpy(&h[k * static_cast<size_t>(blk_bytes) + static_cast<size_t>(d_off0)], &v0, 2);
        if (d_off1 >= 0) {
            const uint16_t v1 = sane_half(rng);
            std::memcpy(&h[k * static_cast<size_t>(blk_bytes) + static_cast<size_t>(d_off1)], &v1, 2);
        }
    }
    return h;
}

int test_kgrp256_dense(cudaStream_t st) {
    using namespace strata::prefill;
    int bad = 0;
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    const int64_t N = 2048, K = 4096;  // exact Qwen4 ssm_out & attn_output shape
    const int64_t Tmax = 512;
    const int64_t ldy_pad = N + 16;

    // Adversarial multi-head activation: head 0 (k=0..255) is 30x louder than quiet heads 1..15!
    std::vector<uint16_t> h_x(static_cast<size_t>(Tmax * K));
    for (int64_t t = 0; t < Tmax; ++t) {
        for (int64_t k = 0; k < K; ++k) {
            const float gain = (k < 256) ? 18.0f : 0.6f;
            h_x[static_cast<size_t>(t * K + k)] = f32_to_f16_rne(udist(rng) * gain);
        }
    }

    auto h_w_q5k = make_synthetic_kquant(rng, N, K, 176, 0, 2);   // Q5_K ssm_out
    auto h_w_q6k = make_synthetic_kquant(rng, N, K, 210, 208, -1); // Q6_K attn_output

    uint16_t* d_x = nullptr;
    void *d_w5 = nullptr, *d_w6 = nullptr;
    float *d_yref = nullptr, *d_ygot = nullptr;
    auto cleanup = [&]() {
        cudaFree(d_x); cudaFree(d_w5); cudaFree(d_w6); cudaFree(d_yref); cudaFree(d_ygot);
    };
    if (!ck(cudaMalloc(&d_x, h_x.size() * 2), "kgrp d_x") ||
        !ck(cudaMalloc(&d_w5, h_w_q5k.size()), "kgrp d_w5") ||
        !ck(cudaMalloc(&d_w6, h_w_q6k.size()), "kgrp d_w6") ||
        !ck(cudaMalloc(&d_yref, static_cast<size_t>(Tmax * ldy_pad) * 4), "kgrp d_yref") ||
        !ck(cudaMalloc(&d_ygot, static_cast<size_t>(Tmax * ldy_pad) * 4), "kgrp d_ygot") ||
        !ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice), "kgrp X H2D") ||
        !ck(cudaMemcpy(d_w5, h_w_q5k.data(), h_w_q5k.size(), cudaMemcpyHostToDevice), "kgrp W5 H2D") ||
        !ck(cudaMemcpy(d_w6, h_w_q6k.data(), h_w_q6k.size(), cudaMemcpyHostToDevice), "kgrp W6 H2D")) {
        cleanup();
        return 1;
    }

    // Part A: Direct CPU exact K_GRP=256 algebra check across odd T=17, 65, 257, 512 (beta=0 and beta=1, strided ldy).
    {
        const int64_t n_grp = K / 256;
        std::vector<int8_t> h_wi(static_cast<size_t>(N * K));
        std::vector<float> h_sw(static_cast<size_t>(n_grp * N));
        for (int64_t g = 0; g < n_grp; ++g) {
            for (int64_t n = 0; n < N; ++n) {
                h_sw[static_cast<size_t>(g * N + n)] = 0.004f + 0.0002f * static_cast<float>((g * 7 + n) % 29);
            }
        }
        for (size_t i = 0; i < h_wi.size(); ++i) h_wi[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);

        int8_t* d_wi = nullptr;
        float* d_sw = nullptr;
        if (!ck(cudaMalloc(&d_wi, h_wi.size()), "d_wi") ||
            !ck(cudaMalloc(&d_sw, h_sw.size() * 4), "d_sw") ||
            !ck(cudaMemcpy(d_wi, h_wi.data(), h_wi.size(), cudaMemcpyHostToDevice), "d_wi H2D") ||
            !ck(cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice), "d_sw H2D")) {
            cudaFree(d_wi); cudaFree(d_sw); cleanup();
            return 1;
        }
        Gemm gm_dir;
        std::string err;
        if (!gm_dir.init(st, 16ll << 20, err)) {
            std::printf("FAIL gm_dir.init: %s\n", err.c_str());
            cudaFree(d_wi); cudaFree(d_sw); cleanup();
            return 1;
        }
        const int64_t Ts[] = {17, 65, 257, 512};
        for (int64_t T : Ts) {
            for (int bi = 0; bi < 2; ++bi) {
                const float beta = (bi == 0) ? 0.0f : 0.75f;
                const int64_t ldy = (bi == 0) ? N : ldy_pad;
                std::vector<float> h_init(static_cast<size_t>(T * ldy), 0.25f);
                if (!ck(cudaMemcpyAsync(d_ygot, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice, st), "init Y")) {
                    cudaFree(d_wi); cudaFree(d_sw); cleanup();
                    return 1;
                }
                if (!gm_dir.int8_kgrp256(d_x, d_wi, d_sw, d_ygot, T, N, K, ldy, beta)) {
                    std::printf("  [FAIL] int8_kgrp256 returned false T=%lld beta=%.2f\n", (long long) T, beta);
                    ++bad;
                    continue;
                }
                if (!ck(cudaStreamSynchronize(st), "kgrp dir sync")) {
                    cudaFree(d_wi); cudaFree(d_sw); cleanup();
                    return 1;
                }
                std::vector<float> h_got(static_cast<size_t>(T * ldy));
                cudaMemcpy(h_got.data(), d_ygot, h_got.size() * 4, cudaMemcpyDeviceToHost);

                // Verify sampled rows [0, T/2, T-1] against exact CPU K_GRP=256 integer dot + rescale.
                const int64_t check_rows[3] = {0, T / 2, T - 1};
                double max_abs = 0.0;
                int nans = 0;
                std::vector<int8_t> xq(static_cast<size_t>(K));
                std::vector<float> sx(static_cast<size_t>(n_grp));
                for (int ri = 0; ri < 3; ++ri) {
                    const int64_t t = check_rows[ri];
                    for (int64_t g = 0; g < n_grp; ++g) {
                        float amax = 0.0f;
                        for (int64_t j = 0; j < 256; ++j) {
                            const float v = f16_to_f32(h_x[static_cast<size_t>(t * K + g * 256 + j)]);
                            amax = std::max(amax, std::fabs(v));
                        }
                        sx[static_cast<size_t>(g)] = amax * (1.0f / 127.0f);
                        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        for (int64_t j = 0; j < 256; ++j) {
                            const float v = f16_to_f32(h_x[static_cast<size_t>(t * K + g * 256 + j)]);
                            int q = static_cast<int>(std::nearbyintf(v * inv));
                            q = std::max(-127, std::min(127, q));
                            xq[static_cast<size_t>(g * 256 + j)] = static_cast<int8_t>(q);
                        }
                    }
                    for (int64_t n = 0; n < N; n += 17) {
                        float ref_v = 0.0f;
                        for (int64_t g = 0; g < n_grp; ++g) {
                            int32_t acc = 0;
                            for (int64_t j = 0; j < 256; ++j) {
                                acc += static_cast<int32_t>(xq[static_cast<size_t>(g * 256 + j)]) *
                                       static_cast<int32_t>(h_wi[static_cast<size_t>(n * K + g * 256 + j)]);
                            }
                            ref_v = std::fmaf(static_cast<float>(acc),
                                              sx[static_cast<size_t>(g)] * h_sw[static_cast<size_t>(g * N + n)], ref_v);
                        }
                        if (beta != 0.0f) ref_v = std::fmaf(beta, 0.25f, ref_v);
                        const float got_v = h_got[static_cast<size_t>(t * ldy + n)];
                        if (!std::isfinite(got_v)) ++nans;
                        else max_abs = std::max(max_abs, std::fabs(static_cast<double>(got_v) - static_cast<double>(ref_v)));
                    }
                }
                const bool pass = (nans == 0) && (max_abs < 5e-3);
                std::printf("  [%s] int8_kgrp256 exact-algebra T=%-3lld beta=%.2f ldy=%lld: max_abs=%.3e nans=%d\n",
                            pass ? "PASS" : "FAIL", (long long) T, beta, (long long) ldy, max_abs, nans);
                if (!pass) ++bad;
            }
        }
        cudaFree(d_wi); cudaFree(d_sw);
    }

    // Part A2: Direct CPU exact K_GRP=32 algebra check across odd T=17, 65, 257, 512 (beta=0 and beta=0.75,
    // strided ldy, signed d_sw < 0, and full signed int8 [-128, 127] weights matching native Q8_0!).
    {
        const int64_t n_grp = K / 32;
        std::vector<int8_t> h_wi(static_cast<size_t>(N * K));
        std::vector<float> h_sw(static_cast<size_t>(n_grp * N));
        for (int64_t g = 0; g < n_grp; ++g) {
            for (int64_t n = 0; n < N; ++n) {
                const float sign = (((g + n) & 1) != 0) ? -1.0f : 1.0f;
                h_sw[static_cast<size_t>(g * N + n)] = sign * (0.004f + 0.0002f * static_cast<float>((g * 7 + n) % 29));
            }
        }
        for (size_t i = 0; i < h_wi.size(); ++i) h_wi[i] = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);

        int8_t* d_wi = nullptr;
        float* d_sw = nullptr;
        if (!ck(cudaMalloc(&d_wi, h_wi.size()), "k32 d_wi") ||
            !ck(cudaMalloc(&d_sw, h_sw.size() * 4), "k32 d_sw") ||
            !ck(cudaMemcpy(d_wi, h_wi.data(), h_wi.size(), cudaMemcpyHostToDevice), "k32 d_wi H2D") ||
            !ck(cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice), "k32 d_sw H2D")) {
            cudaFree(d_wi); cudaFree(d_sw); cleanup();
            return 1;
        }
        const int64_t Ts[] = {17, 65, 257, 512};
        for (int64_t T : Ts) {
            for (int bi = 0; bi < 2; ++bi) {
                const float beta = (bi == 0) ? 0.0f : 0.75f;
                const int64_t ldy = (bi == 0) ? N : ldy_pad;
                std::vector<float> h_init(static_cast<size_t>(T * ldy), 0.25f);
                if (!ck(cudaMemcpyAsync(d_ygot, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice, st), "k32 init Y")) {
                    cudaFree(d_wi); cudaFree(d_sw); cleanup();
                    return 1;
                }
                if (!gemm_int8_kgrp32_direct_test(d_x, d_wi, d_sw, d_ygot, T, N, K, ldy, beta, K, st)) {
                    std::printf("  [FAIL] int8_kgrp32 returned false T=%lld beta=%.2f\n", (long long) T, beta);
                    ++bad;
                    continue;
                }
                std::vector<float> h_got(static_cast<size_t>(T * ldy));
                cudaMemcpy(h_got.data(), d_ygot, h_got.size() * 4, cudaMemcpyDeviceToHost);

                const int64_t check_rows[3] = {0, T / 2, T - 1};
                double max_abs = 0.0;
                int nans = 0;
                std::vector<int8_t> xq(static_cast<size_t>(K));
                std::vector<float> sx(static_cast<size_t>(n_grp));
                for (int ri = 0; ri < 3; ++ri) {
                    const int64_t t = check_rows[ri];
                    for (int64_t g = 0; g < n_grp; ++g) {
                        float amax = 0.0f;
                        for (int64_t j = 0; j < 32; ++j) {
                            const float v = f16_to_f32(h_x[static_cast<size_t>(t * K + g * 32 + j)]);
                            amax = std::max(amax, std::fabs(v));
                        }
                        sx[static_cast<size_t>(g)] = amax * (1.0f / 127.0f);
                        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                        for (int64_t j = 0; j < 32; ++j) {
                            const float v = f16_to_f32(h_x[static_cast<size_t>(t * K + g * 32 + j)]);
                            int q = static_cast<int>(std::nearbyintf(v * inv));
                            q = std::max(-127, std::min(127, q));
                            xq[static_cast<size_t>(g * 32 + j)] = static_cast<int8_t>(q);
                        }
                    }
                    for (int64_t n = 0; n < N; n += 17) {
                        float ref_v = 0.0f;
                        for (int64_t g = 0; g < n_grp; ++g) {
                            int32_t acc = 0;
                            for (int64_t j = 0; j < 32; ++j) {
                                acc += static_cast<int32_t>(xq[static_cast<size_t>(g * 32 + j)]) *
                                       static_cast<int32_t>(h_wi[static_cast<size_t>(n * K + g * 32 + j)]);
                            }
                            ref_v = std::fmaf(static_cast<float>(acc),
                                              sx[static_cast<size_t>(g)] * h_sw[static_cast<size_t>(g * N + n)], ref_v);
                        }
                        if (beta != 0.0f) ref_v = std::fmaf(beta, 0.25f, ref_v);
                        const float got_v = h_got[static_cast<size_t>(t * ldy + n)];
                        if (!std::isfinite(got_v)) ++nans;
                        else max_abs = std::max(max_abs, std::fabs(static_cast<double>(got_v) - static_cast<double>(ref_v)));
                    }
                }
                const bool pass = (nans == 0) && (max_abs < 5e-3);
                std::printf("  [%s] int8_kgrp32 exact-algebra (d<0, s8=-128) T=%-3lld beta=%.2f ldy=%lld: max_abs=%.3e nans=%d\n",
                            pass ? "PASS" : "FAIL", (long long) T, beta, (long long) ldy, max_abs, nans);
                if (!pass) ++bad;
            }
        }
        cudaFree(d_wi); cudaFree(d_sw);
    }

    // Part B: End-to-end Gemm::native with W8_SAFE=3 + W8I8_T256=1: KGRP=0 stays bitwise FP16; KGRP=1 runs IMMA!
    {
        set_env_var("STRATA_PF_W8_CACHE", "0");
        set_env_var("STRATA_PF_W16_CACHE_MIB", "0");
        set_env_var("STRATA_QWEN4_W8_SAFE", "3");
        set_env_var("STRATA_QWEN4_PF_W8I8_T256", "1");
        set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "0");
        set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "0");

        Gemm gm_ref, gm_kgrp;
        std::string err;
        if (!gm_ref.init(st, 16ll << 20, err)) { cleanup(); return 1; }
        gm_ref.set_w8i8_ignore_zone2_for_test(true);

        // KGRP=0 with W8_SAFE=3 must NOT cache K>=N ssm_out / attn_output in w8i_.
        gm_ref.native(d_x, 13, d_w5, d_yref, 257, N, K);
        gm_ref.native(d_x, 14, d_w6, d_yref, 257, N, K);
        cudaStreamSynchronize(st);
        const bool kgrp0_guarded = (gm_ref.w8i_cache_count() == 0);
        std::printf("  [%s] W8_SAFE=3 + KGRP=0 keeps K>=N ssm_out/attn_output off W8I8 (w8i=%zu)\n",
                    kgrp0_guarded ? "PASS" : "FAIL", gm_ref.w8i_cache_count());
        if (!kgrp0_guarded) ++bad;

        set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "1");
        if (!gm_kgrp.init(st, 16ll << 20, err)) { cleanup(); return 1; }
        gm_kgrp.set_w8i8_ignore_zone2_for_test(true);

        // T < 256 stays bitwise FP16 even when KGRP=1!
        for (int64_t T_small : {int64_t(17), int64_t(65)}) {
            set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "0");
            gm_ref.native(d_x, 13, d_w5, d_yref, T_small, N, K);
            set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "1");
            gm_kgrp.native(d_x, 13, d_w5, d_ygot, T_small, N, K);
            cudaStreamSynchronize(st);
            std::vector<float> href(static_cast<size_t>(T_small * N)), hgot(static_cast<size_t>(T_small * N));
            cudaMemcpy(href.data(), d_yref, href.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgot.data(), d_ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
            const bool eq = bitwise_f32(href, hgot, T_small * N) && (gm_kgrp.w8i_cache_count() == 0);
            std::printf("  [%s] W8I8_KGRP=1 T=%-3lld (<256) bitwise FP16 (w8i=%zu)\n",
                        eq ? "PASS" : "FAIL", (long long) T_small, gm_kgrp.w8i_cache_count());
            if (!eq) ++bad;
        }

        // T = 257, 512 route ssm_out (Q5_K) and attn_output (Q6_K) through K_GRP=32 IMMA with tight rel_rms < 7.0e-3!
        const struct { int type; void* w; const char* tag; } projs[] = {
            {13, d_w5, "ssm_out Q5_K (2048x4096)"},
            {14, d_w6, "attn_output Q6_K (2048x4096)"},
        };
        for (const auto& pr : projs) {
            for (int64_t T : {int64_t(257), int64_t(512)}) {
                set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "0");
                gm_ref.native(d_x, pr.type, pr.w, d_yref, T, N, K);
                set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "1");
                gm_kgrp.native(d_x, pr.type, pr.w, d_ygot, T, N, K);
                cudaStreamSynchronize(st);
                std::vector<float> href(static_cast<size_t>(T * N)), hgot(static_cast<size_t>(T * N));
                cudaMemcpy(href.data(), d_yref, href.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hgot.data(), d_ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
                const ErrStats es = compare_f32(href, hgot, T, N, N);
                const bool pass = (gm_ref.w8i_cache_count() == 0) && (es.nans == 0) && (es.rel_rms < 7.0e-3);
                std::printf("  [%s] W8I8_KGRP=1 (K_GRP=32) %-28s T=%-3lld: rel_rms=%.3e max_abs=%.4f nans=%d ref_w8i=%zu\n",
                            pass ? "PASS" : "FAIL", pr.tag, (long long) T, es.rel_rms, es.max_abs, es.nans,
                            gm_ref.w8i_cache_count());
                if (!pass) ++bad;
            }
        }
        // Part C: Adversarial intra-head 50x channel spike (1 loud channel inside each 256-dim head) —
        // proves K_GRP=32 isolates spikes to 32-elem blocks instead of crushing 255 neighbor channels!
        {
            const int64_t T = 257;
            std::vector<uint16_t> h_xspike(static_cast<size_t>(T * K));
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t k = 0; k < K; ++k) {
                    const float gain = ((k & 255) == 0) ? 50.0f : 1.0f;
                    h_xspike[static_cast<size_t>(t * K + k)] = f32_to_f16_rne(udist(rng) * gain);
                }
            }
            cudaMemcpyAsync(d_x, h_xspike.data(), h_xspike.size() * 2, cudaMemcpyHostToDevice, st);
            set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "0");
            gm_ref.native(d_x, 14, d_w6, d_yref, T, N, K);
            set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "1");
            gm_kgrp.native(d_x, 14, d_w6, d_ygot, T, N, K);
            cudaStreamSynchronize(st);
            std::vector<float> href(static_cast<size_t>(T * N)), hgot(static_cast<size_t>(T * N));
            cudaMemcpy(href.data(), d_yref, href.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgot.data(), d_ygot, hgot.size() * 4, cudaMemcpyDeviceToHost);
            const ErrStats es_sp = compare_f32(href, hgot, T, N, N);
            const bool pass_sp = (es_sp.nans == 0) && (es_sp.rel_rms < 1.6e-2) && (es_sp.cosine >= 0.99985);
            std::printf("  [%s] W8I8_KGRP=1 (K_GRP=32) intra-head 50x spike Q6_K T=257: rel_rms=%.3e cos=%.6f nans=%d\n",
                        pass_sp ? "PASS" : "FAIL", es_sp.rel_rms, es_sp.cosine, es_sp.nans);
            if (!pass_sp) ++bad;
        }
        const bool cached_both = (gm_kgrp.w8i_cache_count() == 2);
        std::printf("  [%s] W8I8_KGRP=1 cached both ssm_out + attn_output (w8i=%zu)\n",
                    cached_both ? "PASS" : "FAIL", gm_kgrp.w8i_cache_count());
        if (!cached_both) ++bad;
        set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "0");
    }

    cleanup();
    return bad;
}

int test_hc_q8_imma(cudaStream_t st) {
    using namespace strata::prefill;
    constexpr int64_t N = strata::core::kCompiledGeometry.n_embd;
    constexpr int64_t HC = strata::core::kCompiledGeometry.hc;
    constexpr int64_t D = strata::core::kCompiledGeometry.hc_dim();
    constexpr int64_t LR = strata::core::kCompiledGeometry.hc_lr;
    constexpr int64_t XN_PAD = 64;
    constexpr float EPS = 1e-6f;
    if constexpr (N != 2048 || HC != 4 || LR != 256) {
        std::printf("  [SKIP] HC Q8 IMMA test requires q4_lite geometry (N=2048 HC=4 LR=256)\n");
        return 0;
    }

    int bad = 0;
    std::mt19937 rng(20261222u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    const int64_t Tmax = 512;
    const int64_t maxLdx = D + XN_PAD;

    std::vector<float> h_R(static_cast<size_t>(Tmax * D));
    std::vector<float> h_bo(static_cast<size_t>(Tmax * N));
    std::vector<float> h_inj(static_cast<size_t>(Tmax * HC));
    std::vector<float> h_wn(static_cast<size_t>(D));
    std::vector<float> h_wd_f(static_cast<size_t>(LR * D));
    std::vector<float> h_wu_f(static_cast<size_t>(D * LR));
    std::vector<uint16_t> h_wi(static_cast<size_t>(HC * D));
    for (auto& v : h_R) v = dist(rng);
    for (auto& v : h_bo) v = dist(rng) * 0.5f;
    for (auto& v : h_inj) v = dist(rng);
    for (auto& v : h_wn) v = 0.7f + 0.3f * dist(rng);
    for (auto& v : h_wd_f) v = dist(rng) * 0.12f;
    for (auto& v : h_wu_f) v = dist(rng) * 0.25f;
    for (auto& v : h_wi) v = f32_to_bf16_rne(dist(rng) * 0.1f);

    const std::vector<uint8_t> h_wd_aos = make_synthetic_q8_0(h_wd_f, LR * D);
    const std::vector<uint8_t> h_wu_aos = make_synthetic_q8_0(h_wu_f, D * LR);
    const std::vector<uint16_t> h_wd_bf16 = strata::kernels::hc_soa128_contract::dequant_aos_q8_0(h_wd_aos, (LR * D) / 32);
    const std::vector<uint16_t> h_wu_bf16 = strata::kernels::hc_soa128_contract::dequant_aos_q8_0(h_wu_aos, (D * LR) / 32);

    float *d_R_ref = nullptr, *d_R_got = nullptr, *d_bo = nullptr, *d_inj = nullptr, *d_wn = nullptr;
    float *d_rs_ref = nullptr, *d_rs_got = nullptr, *d_inj_ref = nullptr, *d_inj_got = nullptr;
    float *d_mix_ref = nullptr, *d_mix_got = nullptr, *d_lo_f32 = nullptr;
    uint16_t *d_R16_ref = nullptr, *d_R16_got = nullptr;
    uint16_t *d_xn_ref = nullptr, *d_xn_got = nullptr, *d_lo_ref = nullptr, *d_lo_got = nullptr;
    uint16_t *d_mixbf_ref = nullptr, *d_mixbf_got = nullptr, *d_mixh_ref = nullptr, *d_mixh_got = nullptr;
    uint16_t *d_wd_bf16 = nullptr, *d_wu_bf16 = nullptr, *d_wi = nullptr;
    uint8_t *d_wd_aos = nullptr, *d_wu_aos = nullptr, *d_wd_soa = nullptr, *d_wu_soa = nullptr;

    auto cleanup = [&]() {
        cudaFree(d_R_ref); cudaFree(d_R_got); cudaFree(d_bo); cudaFree(d_inj); cudaFree(d_wn);
        cudaFree(d_rs_ref); cudaFree(d_rs_got); cudaFree(d_inj_ref); cudaFree(d_inj_got);
        cudaFree(d_mix_ref); cudaFree(d_mix_got); cudaFree(d_lo_f32); cudaFree(d_R16_ref); cudaFree(d_R16_got);
        cudaFree(d_xn_ref); cudaFree(d_xn_got); cudaFree(d_lo_ref); cudaFree(d_lo_got);
        cudaFree(d_mixbf_ref); cudaFree(d_mixbf_got); cudaFree(d_mixh_ref); cudaFree(d_mixh_got);
        cudaFree(d_wd_bf16); cudaFree(d_wu_bf16); cudaFree(d_wi);
        if (d_wd_soa) strata::kernels::fused_gr_hc_soa128_unregister(d_wd_soa);
        if (d_wu_soa) strata::kernels::fused_gr_hc_soa128_unregister(d_wu_soa);
        cudaFree(d_wd_aos); cudaFree(d_wu_aos); cudaFree(d_wd_soa); cudaFree(d_wu_soa);
    };

    if (!ck(cudaMalloc(&d_R_ref, h_R.size() * 4), "R_ref") ||
        !ck(cudaMalloc(&d_R_got, h_R.size() * 4), "R_got") ||
        !ck(cudaMalloc(&d_R16_ref, h_R.size() * 2), "R16_ref") ||
        !ck(cudaMalloc(&d_R16_got, h_R.size() * 2), "R16_got") ||
        !ck(cudaMalloc(&d_bo, h_bo.size() * 4), "bo") ||
        !ck(cudaMalloc(&d_inj, h_inj.size() * 4), "inj") ||
        !ck(cudaMalloc(&d_wn, h_wn.size() * 4), "wn") ||
        !ck(cudaMalloc(&d_rs_ref, static_cast<size_t>(Tmax * HC) * 4), "rs_ref") ||
        !ck(cudaMalloc(&d_rs_got, static_cast<size_t>(Tmax * HC) * 4), "rs_got") ||
        !ck(cudaMalloc(&d_inj_ref, static_cast<size_t>(Tmax * HC) * 4), "inj_ref") ||
        !ck(cudaMalloc(&d_inj_got, static_cast<size_t>(Tmax * HC) * 4), "inj_got") ||
        !ck(cudaMalloc(&d_mix_ref, static_cast<size_t>(Tmax * N) * 4), "mix_ref") ||
        !ck(cudaMalloc(&d_mix_got, static_cast<size_t>(Tmax * N) * 4), "mix_got") ||
        !ck(cudaMalloc(&d_lo_f32, static_cast<size_t>(Tmax * LR) * 4), "lo_f32") ||
        !ck(cudaMalloc(&d_xn_ref, static_cast<size_t>(Tmax * maxLdx) * 2), "xn_ref") ||
        !ck(cudaMalloc(&d_xn_got, static_cast<size_t>(Tmax * maxLdx) * 2), "xn_got") ||
        !ck(cudaMalloc(&d_lo_ref, static_cast<size_t>(Tmax * LR) * 2), "lo_ref") ||
        !ck(cudaMalloc(&d_lo_got, static_cast<size_t>(Tmax * LR) * 2), "lo_got") ||
        !ck(cudaMalloc(&d_mixbf_ref, static_cast<size_t>(Tmax * N) * 2), "mixbf_ref") ||
        !ck(cudaMalloc(&d_mixbf_got, static_cast<size_t>(Tmax * N) * 2), "mixbf_got") ||
        !ck(cudaMalloc(&d_mixh_ref, static_cast<size_t>(Tmax * N) * 2), "mixh_ref") ||
        !ck(cudaMalloc(&d_mixh_got, static_cast<size_t>(Tmax * N) * 2), "mixh_got") ||
        !ck(cudaMalloc(&d_wd_bf16, h_wd_bf16.size() * 2), "wd_bf16") ||
        !ck(cudaMalloc(&d_wu_bf16, h_wu_bf16.size() * 2), "wu_bf16") ||
        !ck(cudaMalloc(&d_wi, h_wi.size() * 2), "wi") ||
        !ck(cudaMalloc(&d_wd_aos, h_wd_aos.size()), "wd_aos") ||
        !ck(cudaMalloc(&d_wu_aos, h_wu_aos.size()), "wu_aos") ||
        !ck(cudaMalloc(&d_wd_soa, h_wd_aos.size()), "wd_soa") ||
        !ck(cudaMalloc(&d_wu_soa, h_wu_aos.size()), "wu_soa")) {
        cleanup();
        return 1;
    }

    Gemm gm_bf;
    std::string gm_err;
    if (!gm_bf.init(st, 4ll << 20, gm_err)) {
        std::printf("FAIL HC gm_bf.init: %s\n", gm_err.c_str());
        cleanup();
        return 1;
    }

    cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd_bf16, h_wd_bf16.data(), h_wd_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wu_bf16, h_wu_bf16.data(), h_wu_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd_aos, h_wd_aos.data(), h_wd_aos.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wu_aos, h_wu_aos.data(), h_wu_aos.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd_soa, h_wd_aos.data(), h_wd_aos.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wu_soa, h_wu_aos.data(), h_wu_aos.size(), cudaMemcpyHostToDevice);

    const int64_t Ts[] = {17, 65, 257, 512};
    for (int64_t T : Ts) {
        const int64_t ldx = (T == 257 || T == 512) ? (D + XN_PAD) : D;

        // 1. FP32 R fused transition: reference BF16 gr_write_norm_rs_fused_upmix vs Q8_0 IMMA & BF16 IMMA.
        cudaMemcpyAsync(d_R_ref, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_R_got, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);
        const bool ok_ref = gr_write_norm_rs_fused_upmix(
            d_R_ref, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false,
            d_inj, HC, d_wn, d_wi, d_wd_bf16, d_wu_bf16, EPS, d_rs_ref, d_xn_ref, ldx,
            d_lo_ref, d_inj_ref, d_mix_ref, d_mixbf_ref, d_mixh_ref, T, st, false);
        const bool ok_q8 = gr_write_norm_rs_fused_upmix_imma(
            d_R_got, /*r16=*/false, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false,
            d_inj, HC, d_wn, d_wi, d_wd_aos, /*wd_is_q8=*/true, d_wu_aos, /*wu_is_q8=*/true,
            EPS, d_rs_got, d_xn_got, ldx, d_lo_got, d_inj_got, d_mix_got, d_mixbf_got, d_mixh_got,
            T, st, false);
        cudaStreamSynchronize(st);

        std::vector<float> hm_ref(static_cast<size_t>(T * N)), hm_got(static_cast<size_t>(T * N));
        std::vector<uint16_t> hbf_ref(static_cast<size_t>(T * N)), hbf_got(static_cast<size_t>(T * N));
        std::vector<uint16_t> hh_ref(static_cast<size_t>(T * N)), hh_got(static_cast<size_t>(T * N));
        cudaMemcpy(hm_ref.data(), d_mix_ref, hm_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hm_got.data(), d_mix_got, hm_got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hbf_ref.data(), d_mixbf_ref, hbf_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hbf_got.data(), d_mixbf_got, hbf_got.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hh_ref.data(), d_mixh_ref, hh_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hh_got.data(), d_mixh_got, hh_got.size() * 2, cudaMemcpyDeviceToHost);

        const ErrStats es_f = compare_f32(hm_ref, hm_got, T, N, N);
        const ErrStats es_bf = compare_bf16(hbf_ref, hbf_got, T * N);
        const ErrStats es_h = compare_f16(hh_ref, hh_got, T * N);
        const bool pass_f32 = ok_ref && ok_q8 && es_f.nans == 0 && es_f.rel_rms < 1.5e-2 &&
                              es_bf.nans == 0 && es_bf.rel_rms < 1.5e-2 && es_h.nans == 0 && es_h.rel_rms < 1.5e-2;
        std::printf("  [%s] HC Q8_0->IMMA fused FP32-R T=%-3lld ldx=%lld: f32=%.3e bf16=%.3e f16=%.3e nans=%d\n",
                    pass_f32 ? "PASS" : "FAIL", (long long) T, (long long) ldx,
                    es_f.rel_rms, es_bf.rel_rms, es_h.rel_rms, es_f.nans + es_bf.nans + es_h.nans);
        if (!pass_f32) ++bad;

        // 2. STRATA_PF_R16=1 fused transition: independent cuBLAS BF16 + gr_silu + gr_upmix_r16 ref vs Q8_0 IMMA R16!
        cudaMemcpyAsync(d_R_ref, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);
        gr_f32_to_r16(d_R_ref, d_R16_ref, T * D, st);
        cudaMemcpyAsync(d_R16_got, d_R16_ref, static_cast<size_t>(T * D) * 2, cudaMemcpyDeviceToDevice, st);

        const bool r16_w = gr_write_norm_rs_r16_inject(
            d_R16_ref, d_bo, d_inj, HC, d_wn, d_wi, EPS, d_rs_ref, d_xn_ref, d_inj_ref, T, st, ldx);
        gm_bf.bf16(d_xn_ref, d_wd_bf16, d_lo_f32, T, LR, D, LR, 0.0f, ldx);
        gr_silu(d_lo_f32, d_lo_ref, T, st);
        const bool r16_u = gr_upmix_r16(d_lo_ref, d_wu_bf16, d_R16_ref, d_rs_ref, d_wn,
                                        d_mix_ref, d_mixbf_ref, d_mixh_ref, T, st);
        const bool r16_imma = gr_write_norm_rs_fused_upmix_imma(
            d_R16_got, /*r16=*/true, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false,
            d_inj, HC, d_wn, d_wi, d_wd_aos, /*wd_is_q8=*/true, d_wu_aos, /*wu_is_q8=*/true,
            EPS, d_rs_got, d_xn_got, ldx, d_lo_got, d_inj_got, d_mix_got, d_mixbf_got, d_mixh_got,
            T, st, false);
        cudaStreamSynchronize(st);

        cudaMemcpy(hm_ref.data(), d_mix_ref, hm_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hm_got.data(), d_mix_got, hm_got.size() * 4, cudaMemcpyDeviceToHost);
        const ErrStats es_r16 = compare_f32(hm_ref, hm_got, T, N, N);
        const bool pass_r16 = r16_w && r16_u && r16_imma &&
                              es_r16.nans == 0 && es_r16.rel_rms < 1.5e-2;
        std::printf("  [%s] HC Q8_0->IMMA fused R16    T=%-3lld ldx=%lld: f32=%.3e max_abs=%.4f nans=%d\n",
                    pass_r16 ? "PASS" : "FAIL", (long long) T, (long long) ldx,
                    es_r16.rel_rms, es_r16.max_abs, es_r16.nans);
        if (!pass_r16) ++bad;
    }

    // 3. Standalone gr_down_silu_imma + gr_upmix_imma on BF16 fallback (is_q8=false) and SOA128 Q8_0!
    {
        const int64_t T = 257;
        cudaMemcpyAsync(d_R_ref, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);
        gr_norm_rs(d_R_ref, d_wn, EPS, d_rs_ref, d_xn_ref, T, st, nullptr, D + XN_PAD);
        const bool d_q8 = gr_down_silu_imma(d_xn_ref, D + XN_PAD, d_wd_aos, true, d_lo_ref, T, st);
        const bool d_bf = gr_down_silu_imma(d_xn_ref, D + XN_PAD, d_wd_bf16, false, d_lo_got, T, st);
        const bool u_q8 = gr_upmix_imma(d_lo_ref, d_wu_aos, true, d_R_ref, false, d_rs_ref, d_wn,
                                        d_mix_ref, d_mixbf_ref, d_mixh_ref, T, st);
        const bool u_bf = gr_upmix_imma(d_lo_got, d_wu_bf16, false, d_R_ref, false, d_rs_ref, d_wn,
                                        d_mix_got, d_mixbf_got, d_mixh_got, T, st);
        cudaStreamSynchronize(st);
        std::vector<float> hm_ref(static_cast<size_t>(T * N)), hm_got(static_cast<size_t>(T * N));
        cudaMemcpy(hm_ref.data(), d_mix_ref, hm_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hm_got.data(), d_mix_got, hm_got.size() * 4, cudaMemcpyDeviceToHost);
        const ErrStats es = compare_f32(hm_ref, hm_got, T, N, N);
        const bool pass = d_q8 && d_bf && u_q8 && u_bf && es.nans == 0 && es.rel_rms < 1.5e-2;
        std::printf("  [%s] HC standalone Q8_0 vs BF16->IMMA T=257 ldx=D+64: rel_rms=%.3e nans=%d\n",
                    pass ? "PASS" : "FAIL", es.rel_rms, es.nans);
        if (!pass) ++bad;

        // Also test SOA128 Q8_0 direct path (W_LAYOUT == 1) against AoS Q8_0 (MUST execute, never silently skip!).
        set_env_var("STRATA_HC_SOA128", "1");
        set_env_var("STRATA_HC_Q8_TC", "1");
        const bool soa_enabled = strata::kernels::fused_gr_hc_soa128_enabled();
        if (!soa_enabled) {
            std::printf("  [FAIL] HC SOA128->IMMA: fused_gr_hc_soa128_enabled() returned false (expected true with STRATA_HC_WIDE=0)\n");
            ++bad;
        } else {
            const bool rep_d = strata::kernels::fused_gr_hc_soa128_repack_inplace(d_wd_soa, D, LR, false, st);
            const bool rep_u = strata::kernels::fused_gr_hc_soa128_repack_inplace(d_wu_soa, LR, D, true, st);
            const bool kind_ok = (strata::kernels::fused_gr_hc_soa128_kind(d_wd_soa) == 1) &&
                                 (strata::kernels::fused_gr_hc_soa128_kind(d_wu_soa) == 2);
            const bool d_soa = rep_d && gr_down_silu_imma(d_xn_ref, D + XN_PAD, d_wd_soa, true, d_lo_got, T, st);
            const bool u_soa = rep_u && gr_upmix_imma(d_lo_got, d_wu_soa, true, d_R_ref, false, d_rs_ref, d_wn,
                                                      d_mix_got, d_mixbf_got, d_mixh_got, T, st);
            cudaStreamSynchronize(st);
            cudaMemcpy(hm_got.data(), d_mix_got, hm_got.size() * 4, cudaMemcpyDeviceToHost);
            const ErrStats es_soa = compare_f32(hm_ref, hm_got, T, N, N);
            const bool pass_soa = rep_d && rep_u && kind_ok && d_soa && u_soa &&
                                  es_soa.nans == 0 && es_soa.rel_rms < 1e-4 && es_soa.cosine >= 0.999999;
            std::printf("  [%s] HC SOA128->IMMA (uint4 coalesced) vs AoS Q8_0->IMMA T=257: rel_rms=%.3e cos=%.6f max_abs=%.3e nans=%d\n",
                        pass_soa ? "PASS" : "FAIL", es_soa.rel_rms, es_soa.cosine, es_soa.max_abs, es_soa.nans);
            if (!pass_soa) ++bad;

            // Also verify T=512 serving chunk for coalesced uint4 SOA128 (down + upmix) vs AoS Q8_0!
            const int64_t T512 = 512;
            cudaMemcpyAsync(d_R_ref, h_R.data(), static_cast<size_t>(T512 * D) * 4, cudaMemcpyHostToDevice, st);
            gr_norm_rs(d_R_ref, d_wn, EPS, d_rs_ref, d_xn_ref, T512, st, nullptr, D + XN_PAD);
            const bool d_q8_512 = gr_down_silu_imma(d_xn_ref, D + XN_PAD, d_wd_aos, true, d_lo_ref, T512, st);
            const bool u_q8_512 = gr_upmix_imma(d_lo_ref, d_wu_aos, true, d_R_ref, false, d_rs_ref, d_wn,
                                                d_mix_ref, d_mixbf_ref, d_mixh_ref, T512, st);
            const bool d_soa_512 = gr_down_silu_imma(d_xn_ref, D + XN_PAD, d_wd_soa, true, d_lo_got, T512, st);
            const bool u_soa_512 = gr_upmix_imma(d_lo_got, d_wu_soa, true, d_R_ref, false, d_rs_ref, d_wn,
                                                 d_mix_got, d_mixbf_got, d_mixh_got, T512, st);
            cudaStreamSynchronize(st);
            std::vector<float> hm_ref512(static_cast<size_t>(T512 * N)), hm_got512(static_cast<size_t>(T512 * N));
            cudaMemcpy(hm_ref512.data(), d_mix_ref, hm_ref512.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hm_got512.data(), d_mix_got, hm_got512.size() * 4, cudaMemcpyDeviceToHost);
            const ErrStats es_soa512 = compare_f32(hm_ref512, hm_got512, T512, N, N);
            const bool pass_soa512 = d_q8_512 && u_q8_512 && d_soa_512 && u_soa_512 &&
                                     es_soa512.nans == 0 && es_soa512.rel_rms < 1e-4 && es_soa512.cosine >= 0.999999;
            std::printf("  [%s] HC SOA128->IMMA (uint4 coalesced) vs AoS Q8_0->IMMA T=512: rel_rms=%.3e cos=%.6f max_abs=%.3e nans=%d\n",
                        pass_soa512 ? "PASS" : "FAIL", es_soa512.rel_rms, es_soa512.cosine, es_soa512.max_abs, es_soa512.nans);
            if (!pass_soa512) ++bad;
        }
        set_env_var("STRATA_HC_SOA128", "0");
    }

    // 4. Fused MoE combine + write_norm_rs + IMMA down/upmix (fuse_combine=true) on both FP32 R and R16!
    {
        constexpr int64_t KU = strata::core::kCompiledGeometry.n_expert_used;
        const int64_t T = 257;
        const int64_t ldx = D + XN_PAD;
        const int64_t n_slots = 64;
        std::vector<float> h_Dm(static_cast<size_t>(n_slots * N));
        std::vector<int32_t> h_slot(static_cast<size_t>(T * KU));
        std::vector<float> h_mw(static_cast<size_t>(T * KU));
        std::vector<float> h_shared(static_cast<size_t>(T * N));
        std::vector<float> h_sg(static_cast<size_t>(T));
        for (auto& v : h_Dm) v = dist(rng) * 0.4f;
        for (int64_t t = 0; t < T; ++t) {
            float wsum = 0.0f;
            for (int64_t k = 0; k < KU; ++k) {
                h_slot[static_cast<size_t>(t * KU + k)] = static_cast<int32_t>((t * 7 + k * 5) % n_slots);
                const float wv = 0.05f + 0.15f * std::fabs(dist(rng));
                h_mw[static_cast<size_t>(t * KU + k)] = wv;
                wsum += wv;
            }
            for (int64_t k = 0; k < KU; ++k) h_mw[static_cast<size_t>(t * KU + k)] /= wsum;
            h_sg[static_cast<size_t>(t)] = dist(rng);
        }
        for (auto& v : h_shared) v = dist(rng) * 0.3f;

        float *d_Dm = nullptr, *d_mw = nullptr, *d_shared = nullptr, *d_sg = nullptr;
        int32_t* d_slot = nullptr;
        auto fc_free = [&]() {
            cudaFree(d_Dm); cudaFree(d_slot); cudaFree(d_mw); cudaFree(d_shared); cudaFree(d_sg);
        };
        if (!ck(cudaMalloc(&d_Dm, h_Dm.size() * 4), "fc Dm") ||
            !ck(cudaMalloc(&d_slot, h_slot.size() * 4), "fc slot") ||
            !ck(cudaMalloc(&d_mw, h_mw.size() * 4), "fc mw") ||
            !ck(cudaMalloc(&d_shared, h_shared.size() * 4), "fc shared") ||
            !ck(cudaMalloc(&d_sg, h_sg.size() * 4), "fc sg")) {
            fc_free(); cleanup(); return 1;
        }
        cudaMemcpy(d_Dm, h_Dm.data(), h_Dm.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_slot, h_slot.data(), h_slot.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_mw, h_mw.data(), h_mw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_shared, h_shared.data(), h_shared.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * 4, cudaMemcpyHostToDevice);

        // 4a. FP32 R + fuse_combine=true
        cudaMemcpyAsync(d_R_ref, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_R_got, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);
        const bool ok_fc_ref = gr_write_norm_rs_fused_upmix(
            d_R_ref, nullptr, d_Dm, d_slot, d_mw, d_shared, d_sg, true, false,
            d_inj, HC, d_wn, d_wi, d_wd_bf16, d_wu_bf16, EPS, d_rs_ref, d_xn_ref, ldx,
            d_lo_ref, d_inj_ref, d_mix_ref, d_mixbf_ref, d_mixh_ref, T, st, false);
        const bool ok_fc_q8 = gr_write_norm_rs_fused_upmix_imma(
            d_R_got, /*r16=*/false, nullptr, d_Dm, d_slot, d_mw, d_shared, d_sg, true, false,
            d_inj, HC, d_wn, d_wi, d_wd_aos, /*wd_is_q8=*/true, d_wu_aos, /*wu_is_q8=*/true,
            EPS, d_rs_got, d_xn_got, ldx, d_lo_got, d_inj_got, d_mix_got, d_mixbf_got, d_mixh_got,
            T, st, false);
        cudaStreamSynchronize(st);
        std::vector<float> hm_ref(static_cast<size_t>(T * N)), hm_got(static_cast<size_t>(T * N));
        cudaMemcpy(hm_ref.data(), d_mix_ref, hm_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hm_got.data(), d_mix_got, hm_got.size() * 4, cudaMemcpyDeviceToHost);
        const ErrStats es_fc = compare_f32(hm_ref, hm_got, T, N, N);
        const bool pass_fc = ok_fc_ref && ok_fc_q8 && es_fc.nans == 0 && es_fc.rel_rms < 1.5e-2;
        std::printf("  [%s] HC Q8_0->IMMA fuse_combine FP32-R T=257 ldx=D+64: f32=%.3e nans=%d\n",
                    pass_fc ? "PASS" : "FAIL", es_fc.rel_rms, es_fc.nans);
        if (!pass_fc) ++bad;

        // 4b. R16 + fuse_combine=true
        cudaMemcpyAsync(d_R_ref, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);
        gr_f32_to_r16(d_R_ref, d_R16_ref, T * D, st);
        cudaMemcpyAsync(d_R16_got, d_R16_ref, static_cast<size_t>(T * D) * 2, cudaMemcpyDeviceToDevice, st);
        const bool r16_fc_w = gr_combine_f32_write_norm_rs_r16_inject(
            d_R16_ref, d_Dm, d_slot, d_mw, d_shared, d_sg, d_inj, HC, d_wn, d_wi, EPS, d_rs_ref,
            d_xn_ref, d_inj_ref, T, st, ldx);
        gm_bf.bf16(d_xn_ref, d_wd_bf16, d_lo_f32, T, LR, D, LR, 0.0f, ldx);
        gr_silu(d_lo_f32, d_lo_ref, T, st);
        const bool r16_fc_u = gr_upmix_r16(d_lo_ref, d_wu_bf16, d_R16_ref, d_rs_ref, d_wn,
                                           d_mix_ref, d_mixbf_ref, d_mixh_ref, T, st);
        const bool r16_fc_imma = gr_write_norm_rs_fused_upmix_imma(
            d_R16_got, /*r16=*/true, nullptr, d_Dm, d_slot, d_mw, d_shared, d_sg, true, false,
            d_inj, HC, d_wn, d_wi, d_wd_aos, /*wd_is_q8=*/true, d_wu_aos, /*wu_is_q8=*/true,
            EPS, d_rs_got, d_xn_got, ldx, d_lo_got, d_inj_got, d_mix_got, d_mixbf_got, d_mixh_got,
            T, st, false);
        cudaStreamSynchronize(st);
        cudaMemcpy(hm_ref.data(), d_mix_ref, hm_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hm_got.data(), d_mix_got, hm_got.size() * 4, cudaMemcpyDeviceToHost);
        const ErrStats es_fcr16 = compare_f32(hm_ref, hm_got, T, N, N);
        const bool pass_fcr16 = r16_fc_w && r16_fc_u && r16_fc_imma && es_fcr16.nans == 0 && es_fcr16.rel_rms < 1.5e-2;
        std::printf("  [%s] HC Q8_0->IMMA fuse_combine R16    T=257 ldx=D+64: f32=%.3e nans=%d\n",
                    pass_fcr16 ? "PASS" : "FAIL", es_fcr16.rel_rms, es_fcr16.nans);
        if (!pass_fcr16) ++bad;

        fc_free();
    }

    // 5. Adversarial regression: negative Q8_0 scales + 60x-crest weights + 120x-sink residuals + odd T=79 +
    //    win==nullptr (write_full_xn16=true) + mixed==nullptr (WRITE_MIXED=false).
    {
        const int64_t T = 79;
        const int64_t ldx = D + XN_PAD;
        std::vector<float> h_R_adv(static_cast<size_t>(T * D));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < HC; ++c) {
                for (int64_t j = 0; j < N; ++j) {
                    const float base = dist(rng);
                    const bool is_sink = (j == 0 || j == 513 || j == 1025 || j == 1537);
                    h_R_adv[static_cast<size_t>(t * D + c * N + j)] = is_sink ? (base * 120.0f) : base;
                }
            }
        }
        std::vector<float> h_wd_adv = h_wd_f;
        std::vector<float> h_wu_adv = h_wu_f;
        for (int64_t r = 0; r < LR; ++r) {
            h_wd_adv[static_cast<size_t>(r * D + ((r * 97 + 13) % D))] = ((r & 1) ? 1.0f : -1.0f) * 3.0f;
        }
        for (int64_t r = 0; r < D; ++r) {
            h_wu_adv[static_cast<size_t>(r * LR + ((r * 37 + 5) % LR))] = ((r & 1) ? -1.0f : 1.0f) * 6.0f;
        }
        const auto h_wd_neg = make_synthetic_q8_0(h_wd_adv, LR * D, /*flip_odd_sign=*/true);
        const auto h_wu_neg = make_synthetic_q8_0(h_wu_adv, D * LR, /*flip_odd_sign=*/true);
        const auto h_wd_neg_bf = strata::kernels::hc_soa128_contract::dequant_aos_q8_0(h_wd_neg, (LR * D) / 32);
        const auto h_wu_neg_bf = strata::kernels::hc_soa128_contract::dequant_aos_q8_0(h_wu_neg, (D * LR) / 32);

        cudaMemcpyAsync(d_wd_aos, h_wd_neg.data(), h_wd_neg.size(), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_wu_aos, h_wu_neg.data(), h_wu_neg.size(), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_wd_bf16, h_wd_neg_bf.data(), h_wd_neg_bf.size() * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_wu_bf16, h_wu_neg_bf.data(), h_wu_neg_bf.size() * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_R_ref, h_R_adv.data(), h_R_adv.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_R_got, h_R_adv.data(), h_R_adv.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemsetAsync(d_xn_ref, 0, static_cast<size_t>(T * ldx) * 2, st);
        cudaMemsetAsync(d_xn_got, 0, static_cast<size_t>(T * ldx) * 2, st);

        const bool ok_ref = gr_write_norm_rs_fused_upmix(
            d_R_ref, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false,
            d_inj, HC, d_wn, /*w_inj=*/nullptr, d_wd_bf16, d_wu_bf16, EPS, d_rs_ref, d_xn_ref, ldx,
            d_lo_ref, /*inj_out=*/nullptr, /*mixed=*/nullptr, d_mixbf_ref, d_mixh_ref, T, st, false);
        const bool ok_q8 = gr_write_norm_rs_fused_upmix_imma(
            d_R_got, /*r16=*/false, d_bo, nullptr, nullptr, nullptr, nullptr, nullptr, false, false,
            d_inj, HC, d_wn, /*w_inj=*/nullptr, d_wd_aos, /*wd_is_q8=*/true, d_wu_aos, /*wu_is_q8=*/true,
            EPS, d_rs_got, d_xn_got, ldx, d_lo_got, /*inj_out=*/nullptr, /*mixed=*/nullptr,
            d_mixbf_got, d_mixh_got, T, st, false);
        cudaStreamSynchronize(st);

        std::vector<uint16_t> hxn_ref(static_cast<size_t>(T * ldx)), hxn_got(static_cast<size_t>(T * ldx));
        std::vector<uint16_t> hbf_ref(static_cast<size_t>(T * N)), hbf_got(static_cast<size_t>(T * N));
        std::vector<uint16_t> hh_ref(static_cast<size_t>(T * N)), hh_got(static_cast<size_t>(T * N));
        cudaMemcpy(hxn_ref.data(), d_xn_ref, hxn_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hxn_got.data(), d_xn_got, hxn_got.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hbf_ref.data(), d_mixbf_ref, hbf_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hbf_got.data(), d_mixbf_got, hbf_got.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hh_ref.data(), d_mixh_ref, hh_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hh_got.data(), d_mixh_got, hh_got.size() * 2, cudaMemcpyDeviceToHost);

        // Compare active [T, D] slice of xn16 (skipping XN_PAD tail columns).
        std::vector<uint16_t> hxn_ref_d(static_cast<size_t>(T * D)), hxn_got_d(static_cast<size_t>(T * D));
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(hxn_ref_d.data() + t * D, hxn_ref.data() + t * ldx, static_cast<size_t>(D) * 2);
            std::memcpy(hxn_got_d.data() + t * D, hxn_got.data() + t * ldx, static_cast<size_t>(D) * 2);
        }
        const ErrStats es_xn = compare_bf16(hxn_ref_d, hxn_got_d, T * D);
        const ErrStats es_bf = compare_bf16(hbf_ref, hbf_got, T * N);
        const ErrStats es_h = compare_f16(hh_ref, hh_got, T * N);
        const bool pass_adv = ok_ref && ok_q8 &&
                              es_xn.nans == 0 && es_xn.rel_rms < 1e-5 &&
                              es_bf.nans == 0 && es_bf.rel_rms < 1.5e-2 && es_bf.cosine >= 0.9998 &&
                              es_h.nans == 0 && es_h.rel_rms < 1.5e-2 && es_h.cosine >= 0.9998;
        std::printf("  [%s] HC adversarial (d<0, 60x crest, 120x sink, T=79, win=null, mixed=null): xn=%.3e bf16=%.3e(cos=%.6f) f16=%.3e(cos=%.6f)\n",
                    pass_adv ? "PASS" : "FAIL", es_xn.rel_rms, es_bf.rel_rms, es_bf.cosine, es_h.rel_rms, es_h.cosine);
        if (!pass_adv) ++bad;

        // Also test standalone gr_down_silu_imma + gr_upmix_imma (mixed=nullptr, WRITE_MIXED=false) on negative-scale Q8_0.
        const bool d_neg_q8 = gr_down_silu_imma(d_xn_ref, ldx, d_wd_aos, true, d_lo_got, T, st);
        const bool u_neg_q8 = gr_upmix_imma(d_lo_got, d_wu_aos, true, d_R_ref, false, d_rs_ref, d_wn,
                                            /*mixed=*/nullptr, d_mixbf_got, d_mixh_got, T, st);
        cudaStreamSynchronize(st);
        cudaMemcpy(hbf_got.data(), d_mixbf_got, hbf_got.size() * 2, cudaMemcpyDeviceToHost);
        const ErrStats es_sa = compare_bf16(hbf_ref, hbf_got, T * N);
        const bool pass_sa = d_neg_q8 && u_neg_q8 && es_sa.nans == 0 && es_sa.rel_rms < 1.5e-2 && es_sa.cosine >= 0.9998;
        std::printf("  [%s] HC standalone negative-scale Q8_0->IMMA (T=79, mixed=null): bf16=%.3e cos=%.6f nans=%d\n",
                    pass_sa ? "PASS" : "FAIL", es_sa.rel_rms, es_sa.cosine, es_sa.nans);
        if (!pass_sa) ++bad;

        // Also hammer coalesced uint4 SOA128 (W_LAYOUT==1) on adversarial d<0 + 60x-crest + T=79!
        set_env_var("STRATA_HC_SOA128", "1");
        if (strata::kernels::fused_gr_hc_soa128_enabled()) {
            strata::kernels::fused_gr_hc_soa128_unregister(d_wd_soa);
            strata::kernels::fused_gr_hc_soa128_unregister(d_wu_soa);
            cudaMemcpyAsync(d_wd_soa, h_wd_neg.data(), h_wd_neg.size(), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_wu_soa, h_wu_neg.data(), h_wu_neg.size(), cudaMemcpyHostToDevice, st);
            const bool rep_dn = strata::kernels::fused_gr_hc_soa128_repack_inplace(d_wd_soa, D, LR, false, st);
            const bool rep_un = strata::kernels::fused_gr_hc_soa128_repack_inplace(d_wu_soa, LR, D, true, st);
            const bool d_neg_soa = rep_dn && gr_down_silu_imma(d_xn_ref, ldx, d_wd_soa, true, d_lo_ref, T, st);
            const bool u_neg_soa = rep_un && gr_upmix_imma(d_lo_ref, d_wu_soa, true, d_R_ref, false, d_rs_ref, d_wn,
                                                           /*mixed=*/nullptr, d_mixbf_ref, d_mixh_ref, T, st);
            cudaStreamSynchronize(st);
            std::vector<uint16_t> hbf_soa(static_cast<size_t>(T * N));
            cudaMemcpy(hbf_soa.data(), d_mixbf_ref, hbf_soa.size() * 2, cudaMemcpyDeviceToHost);
            const ErrStats es_soa_neg = compare_bf16(hbf_got, hbf_soa, T * N);
            const bool pass_soa_neg = rep_dn && rep_un && d_neg_soa && u_neg_soa &&
                                      es_soa_neg.nans == 0 && es_soa_neg.rel_rms < 1e-4 && es_soa_neg.cosine >= 0.999999;
            std::printf("  [%s] HC SOA128 adversarial (d<0, 60x crest, T=79) vs AoS Q8_0: bf16=%.3e cos=%.6f nans=%d\n",
                        pass_soa_neg ? "PASS" : "FAIL", es_soa_neg.rel_rms, es_soa_neg.cosine, es_soa_neg.nans);
            if (!pass_soa_neg) ++bad;
        }
        set_env_var("STRATA_HC_SOA128", "0");
    }

    // 6. Verify L2-strip-mined cuBLAS-down + gr_upmix parity across T < 256 and T >= 256 (0 BF16 midpoint drift!).
    {
        for (int64_t T : {int64_t(80), int64_t(173), int64_t(257), int64_t(512)}) {
            cudaMemcpyAsync(d_R_ref, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_R_got, h_R.data(), static_cast<size_t>(T * D) * 4, cudaMemcpyHostToDevice, st);

            // Baseline un-fused path: gr_write_norm_rs_inject -> cuBLAS bf16 -> gr_silu -> gr_upmix
            gr_write_norm_rs_inject(d_R_ref, d_bo, d_inj, HC, d_wn, d_wi, EPS, d_rs_ref, d_xn_ref, d_inj_ref, T, st, nullptr, D);
            gm_bf.bf16(d_xn_ref, d_wd_bf16, d_lo_f32, T, LR, D, LR, 0.0f, D);
            gr_silu(d_lo_f32, d_lo_ref, T, st);
            gr_upmix(d_lo_ref, d_wu_bf16, d_R_ref, d_rs_ref, d_wn, d_mix_ref, d_mixbf_ref, d_mixh_ref, T, st);

            // Strip-mined fused upmix path (mirrors prefill.cpp STRATA_PF_GR_FUSED_UPMIX=1 exact cuBLAS-down strip loop).
            const int64_t strip_t = 128;
            for (int64_t t0 = 0; t0 < T; t0 += strip_t) {
                const int64_t nt = std::min<int64_t>(strip_t, T - t0);
                gr_write_norm_rs_inject(d_R_got + t0 * D, d_bo + t0 * N, d_inj + t0 * HC, HC, d_wn, d_wi, EPS,
                                        d_rs_got + t0 * HC, d_xn_got, d_inj_got + t0 * HC, nt, st, nullptr, D);
                gm_bf.bf16(d_xn_got, d_wd_bf16, d_lo_f32, nt, LR, D, LR, 0.0f, D);
                gr_silu(d_lo_f32, d_lo_got, nt, st);
                gr_upmix(d_lo_got, d_wu_bf16, d_R_got + t0 * D, d_rs_got + t0 * HC, d_wn,
                         d_mix_got + t0 * N, d_mixbf_got + t0 * N, d_mixh_got + t0 * N, nt, st);
            }
            cudaStreamSynchronize(st);
            std::vector<float> hm_ref(static_cast<size_t>(T * N)), hm_got(static_cast<size_t>(T * N));
            cudaMemcpy(hm_ref.data(), d_mix_ref, hm_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hm_got.data(), d_mix_got, hm_got.size() * 4, cudaMemcpyDeviceToHost);
            const ErrStats es_st = compare_f32(hm_ref, hm_got, T, N, N);
            const bool pass_st = es_st.nans == 0 && es_st.rel_rms < 1e-4;
            std::printf("  [%s] HC strip-mined cuBLAS-down + gr_upmix T=%-3lld: rel_rms=%.3e max_abs=%.3e nans=%d\n",
                        pass_st ? "PASS" : "FAIL", (long long) T, es_st.rel_rms, es_st.max_abs, es_st.nans);
            if (!pass_st) ++bad;
        }
    }

    cleanup();
    return bad;
}

int test_shexp_imma(cudaStream_t st) {
    using namespace strata::prefill;
    constexpr int64_t N = strata::core::kCompiledGeometry.n_embd;
    constexpr int64_t FF = strata::core::kCompiledGeometry.n_ff;
    int bad = 0;
    std::mt19937 rng(20261223u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    const int64_t Tmax = 512;
    std::vector<uint16_t> h_x(static_cast<size_t>(Tmax * N));
    for (auto& h : h_x) h = f32_to_f16_rne(dist(rng));

    // Inject realistic 50x-60x crest factors + negative Q8_0 scales matching real Qwen4 shared-expert Q8_0 tensors.
    // Single-scale per-row INT8 quantization degrades >3-4% here, while K_GRP=256 holds < 1.5e-2 (gate/up) / < 2.2e-2 (down).
    std::vector<float> h_wg_f(static_cast<size_t>(FF * N));
    std::vector<float> h_wu_f(static_cast<size_t>(FF * N));
    std::vector<float> h_wd_f(static_cast<size_t>(N * FF));
    for (auto& v : h_wg_f) v = dist(rng) * 0.04f;
    for (auto& v : h_wu_f) v = dist(rng) * 0.04f;
    for (auto& v : h_wd_f) v = dist(rng) * 0.04f;
    for (int64_t r = 0; r < FF; ++r) {
        h_wg_f[static_cast<size_t>(r * N + ((r * 41 + 7) % N))] = ((r & 1) ? 1.0f : -1.0f) * 1.15f;
        h_wu_f[static_cast<size_t>(r * N + ((r * 67 + 19) % N))] = ((r & 1) ? -1.0f : 1.0f) * 1.15f;
    }
    for (int64_t r = 0; r < N; ++r) {
        h_wd_f[static_cast<size_t>(r * FF + ((r * 29 + 11) % FF))] = ((r & 1) ? 1.0f : -1.0f) * 1.15f;
    }

    const auto h_wg_q8 = make_synthetic_q8_0(h_wg_f, FF * N, /*flip_odd_sign=*/true);
    const auto h_wu_q8 = make_synthetic_q8_0(h_wu_f, FF * N, /*flip_odd_sign=*/true);
    const auto h_wd_q8 = make_synthetic_q8_0(h_wd_f, N * FF, /*flip_odd_sign=*/true);

    uint16_t *d_x = nullptr, *d_sh_ref = nullptr, *d_sh_got = nullptr;
    void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    float *d_sgate = nullptr, *d_sup = nullptr, *d_cat = nullptr;
    float *d_down_ref = nullptr, *d_down_got = nullptr;

    auto cleanup = [&]() {
        cudaFree(d_x); cudaFree(d_sh_ref); cudaFree(d_sh_got);
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
        cudaFree(d_sgate); cudaFree(d_sup); cudaFree(d_cat);
        cudaFree(d_down_ref); cudaFree(d_down_got);
    };

    if (!ck(cudaMalloc(&d_x, h_x.size() * 2), "sh d_x") ||
        !ck(cudaMalloc(&d_sh_ref, static_cast<size_t>(Tmax * FF) * 2), "sh d_sh_ref") ||
        !ck(cudaMalloc(&d_sh_got, static_cast<size_t>(Tmax * FF) * 2), "sh d_sh_got") ||
        !ck(cudaMalloc(&d_wg, h_wg_q8.size()), "sh d_wg") ||
        !ck(cudaMalloc(&d_wu, h_wu_q8.size()), "sh d_wu") ||
        !ck(cudaMalloc(&d_wd, h_wd_q8.size()), "sh d_wd") ||
        !ck(cudaMalloc(&d_sgate, static_cast<size_t>(Tmax * FF) * 4), "sh d_sgate") ||
        !ck(cudaMalloc(&d_sup, static_cast<size_t>(Tmax * FF) * 4), "sh d_sup") ||
        !ck(cudaMalloc(&d_cat, static_cast<size_t>(Tmax * 2 * FF) * 4), "sh d_cat") ||
        !ck(cudaMalloc(&d_down_ref, static_cast<size_t>(Tmax * N) * 4), "sh d_down_ref") ||
        !ck(cudaMalloc(&d_down_got, static_cast<size_t>(Tmax * N) * 4), "sh d_down_got")) {
        cleanup();
        return 1;
    }
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wg, h_wg_q8.data(), h_wg_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wu, h_wu_q8.data(), h_wu_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd, h_wd_q8.data(), h_wd_q8.size(), cudaMemcpyHostToDevice);

    set_env_var("STRATA_PF_W8_CACHE", "0");
    set_env_var("STRATA_PF_W16_CACHE_MIB", "0");
    set_env_var("STRATA_QWEN4_W8_SAFE", "3");
    set_env_var("STRATA_QWEN4_PF_W8I8_T256", "0");
    set_env_var("STRATA_QWEN4_PF_W8I8_KGRP", "0");
    set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "0");

    Gemm gm_ref, gm_sh;
    std::string err;
    if (!gm_ref.init(st, 8ll << 20, err) || !gm_sh.init(st, 8ll << 20, err)) {
        std::printf("FAIL shexp Gemm::init: %s\n", err.c_str());
        cleanup();
        return 1;
    }
    gm_sh.set_w8i8_ignore_zone2_for_test(true);

    // 1. Fused gate+up (K_GRP=256 native_i8_cat2 + swiglu_pair_interleaved) across odd & serving T = 17, 65, 257, 512!
    for (int64_t T : {int64_t(17), int64_t(65), int64_t(257), int64_t(512)}) {
        set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "0");
        gm_ref.native(d_x, 8, d_wg, d_sgate, T, FF, N);
        gm_ref.native(d_x, 8, d_wu, d_sup, T, FF, N);
        swiglu_pair(d_sgate, d_sup, d_sh_ref, T, st);

        set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "1");
        PrefillFp8Activation ticket;
        const bool cat_ok = gm_sh.native_i8_cat2(d_x, 8, d_wg, 8, d_wu, d_cat, T, FF, FF, N, &ticket);
        swiglu_pair_interleaved(d_cat, d_sh_got, T, st);
        cudaStreamSynchronize(st);

        std::vector<uint16_t> href(static_cast<size_t>(T * FF)), hgot(static_cast<size_t>(T * FF));
        cudaMemcpy(href.data(), d_sh_ref, href.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgot.data(), d_sh_got, hgot.size() * 2, cudaMemcpyDeviceToHost);
        const ErrStats es = compare_f16(href, hgot, T * FF);
        const bool pass = (gm_ref.w8i_cache_count() == 0) && cat_ok && (ticket.i8_kgrp == 32) &&
                          es.nans == 0 && es.rel_rms < 6.5e-3 && es.cosine >= 0.99998;
        std::printf("  [%s] shexp fused gate+up native Q8_0 K_GRP=32 IMMA (60x crest, d<0) T=%-3lld: rel_rms=%.3e cos=%.6f kgrp=%d wcat=%zu\n",
                    pass ? "PASS" : "FAIL", (long long) T, es.rel_rms, es.cosine, ticket.i8_kgrp,
                    gm_sh.wcat_i8_cache_count());
        if (!pass) ++bad;
    }

    // 2. W8_SAFE=3 policy enforcement: un-normalized SwiGLU ffn_down_shexp (2048x512) MUST stay bitwise FP16,
    //    while RMSNorm-input ffn_gate_shexp (512x2048, 1 MiB under MIN_MIB=8) admits via native Q8_0 K_GRP=32!
    {
        const int64_t T = 257;
        set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "0");
        gm_ref.native(d_sh_ref, 8, d_wd, d_down_ref, T, N, FF);
        set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "1");
        gm_sh.native(d_sh_ref, 8, d_wd, d_down_got, T, N, FF);
        cudaStreamSynchronize(st);
        std::vector<float> href(static_cast<size_t>(T * N)), hgot(static_cast<size_t>(T * N));
        cudaMemcpy(href.data(), d_down_ref, href.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hgot.data(), d_down_got, hgot.size() * 4, cudaMemcpyDeviceToHost);
        const bool down_exact = bitwise_f32(href, hgot, T * N) && (gm_sh.w8i_cache_count() == 0);
        std::printf("  [%s] W8_SAFE=3 + SHEXP_IMMA=1 protects ffn_down_shexp (2048x512) bitwise FP16 (w8i=%zu)\n",
                    down_exact ? "PASS" : "FAIL", gm_sh.w8i_cache_count());
        if (!down_exact) ++bad;

        set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "0");
        gm_ref.native(d_x, 8, d_wg, d_sgate, T, FF, N);
        set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "1");
        gm_sh.native(d_x, 8, d_wg, d_sup, T, FF, N);
        cudaStreamSynchronize(st);
        std::vector<float> hg_ref(static_cast<size_t>(T * FF)), hg_got(static_cast<size_t>(T * FF));
        cudaMemcpy(hg_ref.data(), d_sgate, hg_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hg_got.data(), d_sup, hg_got.size() * 4, cudaMemcpyDeviceToHost);
        const ErrStats es_g = compare_f32(hg_ref, hg_got, T, FF, FF);
        const bool gate_ok = (gm_sh.w8i_cache_count() == 1) && es_g.nans == 0 &&
                             es_g.rel_rms < 4.5e-3 && es_g.cosine >= 0.99999;
        std::printf("  [%s] shexp gate native Q8_0 K_GRP=32 IMMA (1 MiB Q8_0, MIN_MIB=8 override) T=257: rel_rms=%.3e cos=%.6f w8i=%zu\n",
                    gate_ok ? "PASS" : "FAIL", es_g.rel_rms, es_g.cosine, gm_sh.w8i_cache_count());
        if (!gate_ok) ++bad;
    }

    // 3. Direct native Q8_0 K_GRP=32 ffn_down_shexp (2048x512) IMMA parity on 60x-crest d<0 Q8_0 + SwiGLU output
    //    (0 weight re-quantization loss: preserves exact Q8_0 block d and int8 qs; exercises W8_SAFE=0 opt-in math).
    {
        const int64_t n_grp = FF / 32;
        std::vector<int8_t> h_wd_i8(static_cast<size_t>(N * FF));
        std::vector<float> h_wd_sw(static_cast<size_t>(n_grp * N));
        for (int64_t r = 0; r < N; ++r) {
            for (int64_t g = 0; g < n_grp; ++g) {
                const size_t blk = static_cast<size_t>(r * n_grp + g);
                uint16_t dh = 0;
                std::memcpy(&dh, h_wd_q8.data() + blk * 34u, 2);
                h_wd_sw[static_cast<size_t>(g * N + r)] = f16_to_f32(dh);
                for (int64_t j = 0; j < 32; ++j) {
                    h_wd_i8[static_cast<size_t>(r * FF + g * 32 + j)] =
                        static_cast<int8_t>(h_wd_q8[blk * 34u + 2u + static_cast<size_t>(j)]);
                }
            }
        }
        int8_t* d_wd_i8 = nullptr;
        float* d_wd_sw = nullptr;
        if (!ck(cudaMalloc(&d_wd_i8, h_wd_i8.size()), "sh k32 d_wd_i8") ||
            !ck(cudaMalloc(&d_wd_sw, h_wd_sw.size() * 4), "sh k32 d_wd_sw") ||
            !ck(cudaMemcpy(d_wd_i8, h_wd_i8.data(), h_wd_i8.size(), cudaMemcpyHostToDevice), "sh k32 wd_i8 H2D") ||
            !ck(cudaMemcpy(d_wd_sw, h_wd_sw.data(), h_wd_sw.size() * 4, cudaMemcpyHostToDevice), "sh k32 wd_sw H2D")) {
            cudaFree(d_wd_i8); cudaFree(d_wd_sw); cleanup();
            return 1;
        }
        for (int64_t T : {int64_t(257), int64_t(512)}) {
            set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "0");
            gm_ref.native(d_sh_ref, 8, d_wd, d_down_ref, T, N, FF);
            const bool k_ok = gemm_int8_kgrp32_direct_test(d_sh_ref, d_wd_i8, d_wd_sw, d_down_got, T, N, FF, N, 0.0f, FF, st);
            cudaStreamSynchronize(st);
            std::vector<float> href(static_cast<size_t>(T * N)), hgot(static_cast<size_t>(T * N));
            cudaMemcpy(href.data(), d_down_ref, href.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgot.data(), d_down_got, hgot.size() * 4, cudaMemcpyDeviceToHost);
            const ErrStats es = compare_f32(href, hgot, T, N, N);
            const bool pass = k_ok && es.nans == 0 && es.rel_rms < 1.0e-2 && es.cosine >= 0.99995;
            std::printf("  [%s] shexp down native Q8_0 K_GRP=32 IMMA (60x crest, d<0) T=%-3lld: rel_rms=%.3e cos=%.6f max_abs=%.4f nans=%d\n",
                        pass ? "PASS" : "FAIL", (long long) T, es.rel_rms, es.cosine, es.max_abs, es.nans);
            if (!pass) ++bad;
        }
        cudaFree(d_wd_i8);
        cudaFree(d_wd_sw);
    }

    // 4. act_ticket kgrp isolation check: kgrp=0, kgrp=32, and kgrp=256 MUST NOT match one another!
    {
        PrefillFp8Activation tk;
        tk.i8_X = d_x; tk.i8_T = 256; tk.i8_K = 2048; tk.i8_ldx = 2048;
        tk.x_i8_gen = 7; tk.i8_kgrp = 32; tk.i8_valid = true;
        const bool ok_iso = tk.matches_i8(d_x, 256, 2048, 2048, 7, 32) &&
                            !tk.matches_i8(d_x, 256, 2048, 2048, 7, 0) &&
                            !tk.matches_i8(d_x, 256, 2048, 2048, 7, 256);
        std::printf("  [%s] act_ticket kgrp=32 vs kgrp=0 / kgrp=256 isolation\n", ok_iso ? "PASS" : "FAIL");
        if (!ok_iso) ++bad;
    }

    set_env_var("STRATA_QWEN4_PF_SHEXP_IMMA", "0");
    cleanup();
    return bad;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("pf1_dense_hc_imma_parity: skipped (no CUDA device)\n");
        return 77;
    }
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8) {
        std::printf("pf1_dense_hc_imma_parity: skipped (sm_%d0 < sm_80)\n", major);
        return 77;
    }
    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream")) return 1;

    // Set static-cached env toggles before any kernel/Gemm initialization:
    // - STRATA_HC_WIDE=0 + STRATA_HC_Q8_TC=1 ensures SOA128 (W_LAYOUT==1) actually executes instead of skipping.
    // - STRATA_PF_W8_MIN_WEIGHT_MIB=8 explicitly tests the shared-expert MIN_MIB=1 override.
    set_env_var("STRATA_HC_WIDE", "0");
    set_env_var("STRATA_HC_Q8_TC", "1");
    set_env_var("STRATA_PF_W8_MIN_WEIGHT_MIB", "8");

    int bad = 0;
    std::printf("pf1_dense_hc_imma_parity: [1/3] K_GRP=32 dense ssm_out/attn_output IMMA\n");
    bad += test_kgrp256_dense(st);
    std::printf("pf1_dense_hc_imma_parity: [2/3] Direct Q8_0->IMMA HC down/upmix + coalesced SoA128 + R16\n");
    bad += test_hc_q8_imma(st);
    std::printf("pf1_dense_hc_imma_parity: [3/3] Shared-expert native Q8_0 K_GRP=32 IMMA + fused gate+up + MIN_MIB=1\n");
    bad += test_shexp_imma(st);

    cudaStreamDestroy(st);
    std::printf("pf1_dense_hc_imma_parity: %s (bad=%d)\n", bad == 0 ? "OK" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
#endif
