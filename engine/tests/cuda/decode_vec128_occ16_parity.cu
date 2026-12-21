// engine/tests/cuda/decode_vec128_occ16_parity.cu - Parity, odd-tail, misaligned-block/pointer stress,
// compute-sanitizer gate, and Cold-L2 ABBA micro-bench for opt-in decode CUDA vectorization and occupancy kernels:
//   1. STRATA_SH9_VEC128=1|2     (moe_sh9_q4.cuh aligned LDG.128 + __funnelshift_r + SMEM sgrid + 8-tok DOWN reuse, T<=16, 0-ULP)
//   2. STRATA_GDN_AB_OCC16=1     (gdn_ab_multi / split_t __launch_bounds__(64,16), 0-ULP)
//   3. STRATA_GDN_STEP_VEC128=1  (gdn_step_norm_multi / groups / meta / pingpong LDG.128/STG.128, 0-ULP)
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/core/q4_opt.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef STRATA_Q4_OPT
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
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

uint16_t float_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

uint16_t float_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) (sign | 0x7E00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m = (m | 0x800000u) >> (1 - e);
        uint32_t h = sign | (m >> 13);
        uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return (uint16_t) h;
    }
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    if ((m & 0x1FFFu) > 0x1000u || ((m & 0x1FFFu) == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}

uint16_t rand_f16(std::mt19937& rng, bool allow_neg, float lo = 0.002f, float hi = 0.025f) {
    std::uniform_real_distribution<float> ud(lo, hi);
    float v = ud(rng);
    if (allow_neg && (rng() & 1u)) v = -v;
    return float_to_f16(v);
}

struct DiffStats {
    long long bit_diffs = 0;
    long long nonfinite = 0;
    double max_abs = 0.0;
};

DiffStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    DiffStats st;
    const std::size_t n = std::min(ref.size(), got.size());
    for (std::size_t i = 0; i < n; ++i) {
        const float a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++st.nonfinite;
            continue;
        }
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        if (ua != ub) {
            ++st.bit_diffs;
            st.max_abs = std::max(st.max_abs, std::fabs((double) a - (double) b));
        }
    }
    return st;
}

long long compare_bytes(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got) {
    const std::size_t n = std::min(ref.size(), got.size());
    long long diffs = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (ref[i] != got[i]) ++diffs;
    }
    return diffs;
}

// Deterministic well-conditioned quantized block filler for Q8_0(8), Q2_K(10), Q3_K(11),
// IQ3_XXS(18), IQ3_S(21), IQ2_S(22), IQ4_XS(23).
void fill_quant_bytes(int ty, uint8_t* dst, std::size_t n_elems, std::mt19937& rng) {
    const std::size_t row_b = iq_row_bytes(ty, (int64_t) n_elems);
    for (std::size_t i = 0; i < row_b; ++i) dst[i] = (uint8_t) (rng() & 0xFFu);
    if (ty == 8) {
        for (std::size_t b = 0; b < n_elems / 32; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 34u, &d, 2);
        }
    } else if (ty == 10) {   // Q2_K: scales[16], qs[64], dm(4B at +80)
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, false), dm = rand_f16(rng, false);
            std::memcpy(dst + b * 84u + 80u, &d, 2);
            std::memcpy(dst + b * 84u + 82u, &dm, 2);
        }
    } else if (ty == 11) {   // Q3_K: hmask[32], qs[64], scales[12], d(2B at +108)
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 110u + 108u, &d, 2);
        }
    } else if (ty == 18) {   // IQ3_XXS: d(2B at +0), qs[96] -> 98 B
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 98u, &d, 2);
        }
    } else if (ty == 21) {   // IQ3_S: d(2B at +0), ... -> 110 B
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 110u, &d, 2);
        }
    } else if (ty == 22) {   // IQ2_S: d(2B at +0), ... -> 82 B
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 82u, &d, 2);
        }
    } else if (ty == 23) {   // IQ4_XS: d(2B at +0), ... -> 136 B
        for (std::size_t b = 0; b < n_elems / 256; ++b) {
            uint16_t d = rand_f16(rng, true);
            std::memcpy(dst + b * 136u, &d, 2);
        }
    }
}

__global__ void l2_flush_kernel(uint4* buf, std::size_t n_vec, uint32_t seed) {
    const std::size_t idx = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = (std::size_t) gridDim.x * blockDim.x;
    for (std::size_t i = idx; i < n_vec; i += stride) {
        uint4 v = buf[i];
        v.x ^= seed;
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4* buf = nullptr;
    std::size_t n_vec = 0;
    uint32_t tick = 1;
    void init(std::size_t bytes = 160ull * 1024ull * 1024ull) {
        n_vec = bytes / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&buf, n_vec * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(buf, 0x5A, n_vec * sizeof(uint4)));
    }
    void flush(cudaStream_t s) {
        l2_flush_kernel<<<1024, 256, 0, s>>>(buf, n_vec, tick++);
    }
    ~L2Flusher() {
        if (buf) cudaFree(buf);
    }
};

double median_ms(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

// =============================================================================
// 1. STRATA_SH9_VEC128=1 parity + odd-block/misaligned-blob stress
// =============================================================================
int test_sh9_vec128(cudaStream_t s, bool sanitizer_mode) {
    struct Sh9Case {
        const char* name;
        int gu_type;
        int d_type;
        bool use_iq_sh9;
        bool use_kscalar;
        bool use_sh9_iq3s;
        int align_shift_bytes;   // shift blob start inside allocation (even 0..14) to stress misalign!
    };
    const std::vector<Sh9Case> cases = sanitizer_mode
        ? std::vector<Sh9Case>{
              {"IQ3_XXS(18) align+0",  18, 18, true,  false, false, 0},
              {"IQ3_XXS(18) align+6",  18, 18, true,  false, false, 6},
              {"Q3_K(11) align+2",     11, 11, false, true,  false, 2},
              {"Q2_K(10)+Q3_K(11)+12", 10, 11, false, true,  false, 12},
              {"IQ3_S(21) iq_sh9+14",  21, 21, true,  false, false, 14},
              {"IQ2_S(22) iq_sh9+4",   22, 22, true,  false, false, 4},
              {"IQ4_XS(23) iq_sh9+8",  23, 23, true,  false, false, 8},
          }
        : std::vector<Sh9Case>{
              {"IQ3_XXS(18) align+0",    18, 18, true,  false, false, 0},
              {"IQ3_XXS(18) align+2",    18, 18, true,  false, false, 2},
              {"IQ3_XXS(18) align+6",    18, 18, true,  false, false, 6},
              {"IQ3_XXS(18) align+14",   18, 18, true,  false, false, 14},
              {"Q3_K(11) align+0",       11, 11, false, true,  false, 0},
              {"Q3_K(11) align+4",       11, 11, false, true,  false, 4},
              {"Q3_K(11) align+10",      11, 11, false, true,  false, 10},
              {"Q2_K(10) align+8",       10, 10, false, true,  false, 8},
              {"Q2_K(10)+Q3_K(11)+12",   10, 11, false, true,  false, 12},
              {"IQ3_S(21) iq_sh9+0",     21, 21, true,  false, false, 0},
              {"IQ3_S(21) iq_sh9+14",    21, 21, true,  false, false, 14},
              {"IQ3_S(21) sh9_iq3s+6",   21, 21, false, false, true,  6},
              {"IQ2_S(22) iq_sh9+4",     22, 22, true,  false, false, 4},
              {"IQ4_XS(23) iq_sh9+8",    23, 23, true,  false, false, 8},
          };

    constexpr int64_t N_EMBD = 2048;
    constexpr int64_t N_FF = 512;
    const std::vector<int> token_counts = sanitizer_mode
        ? std::vector<int>{1, 5, 9}
        : std::vector<int>{1, 2, 3, 4, 5, 7, 8, 9, 12, 16};

    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 0.45f);

    // Prepare max 16 tokens of activations (quantized to q8_1 on GPU).
    constexpr int MAX_TOK = 16;
    std::vector<float> h_x((std::size_t) MAX_TOK * N_EMBD);
    for (auto& v : h_x) v = nd(rng);
    float* d_xf = nullptr;
    void* d_xq = nullptr;
    const std::size_t q8_1_tok_bytes = (std::size_t) (N_EMBD / 32) * 36u;
    CUDA_CHECK(cudaMalloc(&d_xf, h_x.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xq, (std::size_t) MAX_TOK * q8_1_tok_bytes));
    CUDA_CHECK(cudaMemcpy(d_xf, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    quantize_q8_1_rows(d_xf, MAX_TOK, N_EMBD, d_xq, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    // Prepare Q8_0 shared expert weights (gate, up: 512x2048; down: 2048x512).
    const std::size_t sh_gu_bytes = (std::size_t) N_FF * iq_row_bytes(8, N_EMBD);
    const std::size_t sh_dn_bytes = (std::size_t) N_EMBD * iq_row_bytes(8, N_FF);
    std::vector<uint8_t> h_sh_g(sh_gu_bytes), h_sh_u(sh_gu_bytes), h_sh_d(sh_dn_bytes);
    fill_quant_bytes(8, h_sh_g.data(), (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(8, h_sh_u.data(), (std::size_t) N_FF * N_EMBD, rng);
    fill_quant_bytes(8, h_sh_d.data(), (std::size_t) N_EMBD * N_FF, rng);
    uint8_t *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_d = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sh_g, sh_gu_bytes));
    CUDA_CHECK(cudaMalloc(&d_sh_u, sh_gu_bytes));
    CUDA_CHECK(cudaMalloc(&d_sh_d, sh_dn_bytes));
    CUDA_CHECK(cudaMemcpy(d_sh_g, h_sh_g.data(), sh_gu_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_u, h_sh_u.data(), sh_gu_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_d, h_sh_d.data(), sh_dn_bytes, cudaMemcpyHostToDevice));

    // Scratch & outputs (up to 3 groups, max 24 entries so hot expert has up to 16 entries -> 8-tok s_hq_hi + multi-tile c0!)
    constexpr int MAX_GROUPS = 3;
    constexpr int MAX_ENTRIES = 24;
    const std::size_t scratch_bytes = native_expert_scratch_bytes(MAX_ENTRIES, N_FF);
    const std::size_t sh_hq_bytes = (std::size_t) MAX_TOK * (std::size_t) (N_FF / 32) * 36u;
    void* d_scratch = nullptr;
    void* d_sh_hq = nullptr;
    float *d_out = nullptr, *d_sh_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));
    CUDA_CHECK(cudaMalloc(&d_sh_hq, sh_hq_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, (std::size_t) MAX_ENTRIES * N_EMBD * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_out, (std::size_t) MAX_TOK * N_EMBD * 4));

    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_grp_ptr, MAX_GROUPS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_grp_start, (MAX_GROUPS + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_dst, MAX_ENTRIES * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_tok, MAX_ENTRIES * sizeof(int32_t)));

    int failures = 0;
    int checks = 0;

    for (const Sh9Case& tc : cases) {
        NativeExpertLayout L = native_expert_layout(tc.gu_type, tc.d_type, N_EMBD, N_FF);
        // Allocate 2 tight blobs: blob 0 shifted by tc.align_shift_bytes (even 0..14),
        // blob 1 exact-size cudaMalloc (ZERO trailing padding -> strict memcheck OOB edge test!).
        uint8_t* d_blob0_raw = nullptr;
        uint8_t* d_blob1_tight = nullptr;
        CUDA_CHECK(cudaMalloc(&d_blob0_raw, L.bytes + (std::size_t) tc.align_shift_bytes));
        CUDA_CHECK(cudaMalloc(&d_blob1_tight, L.bytes));
        std::vector<uint8_t> h_blob0(L.bytes), h_blob1(L.bytes);
        fill_quant_bytes(tc.gu_type, h_blob0.data(), (std::size_t) N_FF * N_EMBD, rng);
        fill_quant_bytes(tc.gu_type, h_blob0.data() + L.up_off, (std::size_t) N_FF * N_EMBD, rng);
        fill_quant_bytes(tc.d_type,  h_blob0.data() + L.down_off, (std::size_t) N_EMBD * N_FF, rng);
        fill_quant_bytes(tc.gu_type, h_blob1.data(), (std::size_t) N_FF * N_EMBD, rng);
        fill_quant_bytes(tc.gu_type, h_blob1.data() + L.up_off, (std::size_t) N_FF * N_EMBD, rng);
        fill_quant_bytes(tc.d_type,  h_blob1.data() + L.down_off, (std::size_t) N_EMBD * N_FF, rng);
        CUDA_CHECK(cudaMemcpy(d_blob0_raw + tc.align_shift_bytes, h_blob0.data(), L.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_blob1_tight, h_blob1.data(), L.bytes, cudaMemcpyHostToDevice));

        const unsigned long long h_ptrs[2] = {
            reinterpret_cast<unsigned long long>(d_blob0_raw + tc.align_shift_bytes),
            reinterpret_cast<unsigned long long>(d_blob1_tight),
        };
        CUDA_CHECK(cudaMemcpy(d_grp_ptr, h_ptrs, 2 * sizeof(unsigned long long), cudaMemcpyHostToDevice));

        // Configure env for this case
        set_env_val("STRATA_MOE_SH9", "1");
        set_env_val("STRATA_GU_NT512", "1");
        set_env_val("STRATA_EXP_MODE", "8");
        set_env_val("STRATA_IQ3_SH9", tc.use_iq_sh9 ? "1" : "0");
        set_env_val("STRATA_QWEN4_DECODE_MOE_KSCALAR", tc.use_kscalar ? "1" : "0");
        set_env_val("STRATA_SH9_IQ3S", tc.use_sh9_iq3s ? "1" : "0");

        if (!native_expert_sh9_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff)) {
            std::fprintf(stderr, "[FAIL] sh9_vec128 %s: native_expert_sh9_supported returned false!\n", tc.name);
            ++failures;
            CUDA_CHECK(cudaFree(d_blob0_raw));
            CUDA_CHECK(cudaFree(d_blob1_tight));
            continue;
        }

        for (int ntok : token_counts) {
            // Group 0 gets `ntok` entries (exercises 1..8, incl. multi-wave c0 reuse at ntok>=5!)
            // Group 1 (exact-size tight blob) gets `min(ntok, 3)` entries (exercises odd cn & tight edge).
            const int g0_n = ntok;
            const int g1_n = std::min(ntok, 3);
            const int n_ent = g0_n + g1_n;
            const int32_t h_gs[3] = {0, g0_n, n_ent};
            const int32_t h_ng = 2;
            std::vector<int32_t> h_dst(n_ent), h_tok(n_ent);
            for (int e = 0; e < n_ent; ++e) {
                h_dst[e] = e;
                h_tok[e] = e % ntok;
            }
            CUDA_CHECK(cudaMemcpy(d_grp_start, h_gs, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_n_groups, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_dst, h_dst.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_tok, h_tok.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice));

            std::vector<float> out_arm[2], sh_out_arm[2];
            std::vector<uint8_t> sh_hq_arm[2];
            const bool mode1_fmt =
                (L.gu_type == 11 && L.d_type == 11) ||
                (L.gu_type == 18 && L.d_type == 18) ||
                (L.gu_type == 21 && L.d_type == 21);
            const char* active_mode = (mode1_fmt && (ntok == 1 || (ntok & 1) == 0)) ? "1" : "2";
            for (int arm = 0; arm < 2; ++arm) {
                set_env_val("STRATA_SH9_VEC128", arm == 0 ? "0" : active_mode);
                CUDA_CHECK(cudaMemsetAsync(d_out, 0xff, (std::size_t) n_ent * N_EMBD * 4, s));
                CUDA_CHECK(cudaMemsetAsync(d_sh_out, 0xff, (std::size_t) ntok * N_EMBD * 4, s));
                CUDA_CHECK(cudaMemsetAsync(d_sh_hq, 0xff, (std::size_t) ntok * (N_FF / 32) * 36u, s));
                const bool ok = native_expert_grouped_sh9(
                    L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                    2, n_ent, d_xq, d_scratch, d_out,
                    d_sh_g, d_sh_u, d_sh_d, d_sh_hq, d_sh_out, ntok, s);
                if (!ok) {
                    std::fprintf(stderr, "[FAIL] sh9_vec128 %s ntok=%d arm=%d: returned false\n", tc.name, ntok, arm);
                    ++failures;
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                out_arm[arm].resize((std::size_t) n_ent * N_EMBD);
                sh_out_arm[arm].resize((std::size_t) ntok * N_EMBD);
                sh_hq_arm[arm].resize((std::size_t) ntok * (N_FF / 32) * 36u);
                CUDA_CHECK(cudaMemcpy(out_arm[arm].data(), d_out, out_arm[arm].size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(sh_out_arm[arm].data(), d_sh_out, sh_out_arm[arm].size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(sh_hq_arm[arm].data(), d_sh_hq, sh_hq_arm[arm].size(), cudaMemcpyDeviceToHost));
            }
            set_env_val("STRATA_SH9_VEC128", "0");

            const DiffStats ds_out = compare_f32(out_arm[0], out_arm[1]);
            const DiffStats ds_sh = compare_f32(sh_out_arm[0], sh_out_arm[1]);
            const long long hq_diffs = compare_bytes(sh_hq_arm[0], sh_hq_arm[1]);
            ++checks;
            if (ds_out.nonfinite || ds_out.bit_diffs || ds_sh.nonfinite || ds_sh.bit_diffs || hq_diffs) {
                std::fprintf(stderr,
                             "[FAIL] sh9_vec128 %s ntok=%d: out_bits=%lld (max=%.3e nf=%lld) "
                             "sh_out_bits=%lld (max=%.3e nf=%lld) sh_hq_bytes=%lld\n",
                             tc.name, ntok, ds_out.bit_diffs, ds_out.max_abs, ds_out.nonfinite,
                             ds_sh.bit_diffs, ds_sh.max_abs, ds_sh.nonfinite, hq_diffs);
                ++failures;
            }
        }

        // Also verify WITH_SH9=false path (native_expert_grouped) for IQ types across 8-tok reuse + 2nd tile!
        if (tc.use_iq_sh9) {
            const int g0_n = sanitizer_mode ? 5 : 10;
            const int g1_n = 3;
            const int n_ent = g0_n + g1_n;
            const int32_t h_gs[3] = {0, g0_n, n_ent};
            const int32_t h_ng = 2;
            std::vector<int32_t> h_dst(n_ent), h_tok(n_ent);
            for (int e = 0; e < n_ent; ++e) {
                h_dst[e] = e;
                h_tok[e] = e % MAX_TOK;
            }
            CUDA_CHECK(cudaMemcpy(d_grp_start, h_gs, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_n_groups, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_dst, h_dst.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_tok, h_tok.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice));

            const char* iq_mode = (L.gu_type == 18 || L.gu_type == 21) ? "1" : "2";
            std::vector<float> out_arm[2];
            for (int arm = 0; arm < 2; ++arm) {
                set_env_val("STRATA_SH9_VEC128", arm == 0 ? "0" : iq_mode);
                CUDA_CHECK(cudaMemsetAsync(d_out, 0xff, (std::size_t) n_ent * N_EMBD * 4, s));
                native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                      2, n_ent, d_xq, d_scratch, d_out, s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                out_arm[arm].resize((std::size_t) n_ent * N_EMBD);
                CUDA_CHECK(cudaMemcpy(out_arm[arm].data(), d_out, out_arm[arm].size() * 4, cudaMemcpyDeviceToHost));
            }
            set_env_val("STRATA_SH9_VEC128", "0");
            const DiffStats ds = compare_f32(out_arm[0], out_arm[1]);
            ++checks;
            if (ds.nonfinite || ds.bit_diffs) {
                std::fprintf(stderr, "[FAIL] sh9_vec128(WITH_SH9=false, mode=%s) %s: bits=%lld max=%.3e nf=%lld\n",
                             iq_mode, tc.name, ds.bit_diffs, ds.max_abs, ds.nonfinite);
                ++failures;
            }
        }

        CUDA_CHECK(cudaFree(d_blob0_raw));
        CUDA_CHECK(cudaFree(d_blob1_tight));
    }

    set_env_val("STRATA_SH9_VEC128", "0");
    set_env_val("STRATA_IQ3_SH9", "0");
    set_env_val("STRATA_QWEN4_DECODE_MOE_KSCALAR", "0");
    set_env_val("STRATA_SH9_IQ3S", "0");
    set_env_val("STRATA_MOE_SH9", "0");

    CUDA_CHECK(cudaFree(d_xf)); CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_sh_g)); CUDA_CHECK(cudaFree(d_sh_u)); CUDA_CHECK(cudaFree(d_sh_d));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_sh_hq));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_sh_out));
    CUDA_CHECK(cudaFree(d_grp_ptr)); CUDA_CHECK(cudaFree(d_grp_start));
    CUDA_CHECK(cudaFree(d_n_groups)); CUDA_CHECK(cudaFree(d_ent_dst)); CUDA_CHECK(cudaFree(d_ent_tok));

    if (failures == 0) {
        std::printf("[PASS] STRATA_SH9_VEC128={1(Q3_K/IQ3_XXS/IQ3_S),2(all6)}: %d/%d cases bit-exact 0-ULP (0 bit diffs across IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS/Q3_K/Q2_K + Q8_0 sh9 + 8-tok reuse + T=1..16 + misaligned + tight-edge)\n",
                    checks, checks);
    }
    return failures;
}

// =============================================================================
// 2. STRATA_GDN_AB_OCC16=1 parity (direct + SPLIT_T)
// =============================================================================
int test_gdn_ab_occ16(cudaStream_t s, bool sanitizer_mode) {
    struct Shape { int n_embd; int h_v; const char* tag; };
    const std::vector<Shape> shapes = sanitizer_mode
        ? std::vector<Shape>{{2048, 32, "q4_lite"}, {1032, 17, "odd_tail"}}
        : std::vector<Shape>{{2048, 32, "q4_lite"}, {2560, 32, "flash_next"}, {2048, 31, "odd_hv"}, {1032, 17, "odd_embd_hv"}};
    const std::vector<int> ts = sanitizer_mode
        ? std::vector<int>{1, 2, 4, 6, 8}
        : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 13, 16};

    std::mt19937 rng(20261219u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    int failures = 0, checks = 0;
    for (const Shape& sh : shapes) {
        constexpr int MAX_T = 16;
        std::vector<float> h_x((std::size_t) MAX_T * sh.n_embd);
        std::vector<uint16_t> h_wa((std::size_t) sh.h_v * sh.n_embd), h_wb((std::size_t) sh.h_v * sh.n_embd);
        std::vector<float> h_dt(sh.h_v), h_sa(sh.h_v);
        for (auto& v : h_x) v = nd(rng);
        for (auto& v : h_wa) v = float_to_bf16(nd(rng) * 0.15f);
        for (auto& v : h_wb) v = float_to_bf16(nd(rng) * 0.15f);
        for (auto& v : h_dt) v = nd(rng);
        for (auto& v : h_sa) v = -std::fabs(nd(rng)) - 0.1f;

        float *d_x = nullptr, *d_dt = nullptr, *d_sa = nullptr, *d_g = nullptr, *d_b = nullptr;
        uint16_t *d_wa = nullptr, *d_wb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_wa, h_wa.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_wb, h_wb.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sa, h_sa.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_g, (std::size_t) MAX_T * sh.h_v * 4));
        CUDA_CHECK(cudaMalloc(&d_b, (std::size_t) MAX_T * sh.h_v * 4));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sa, h_sa.data(), h_sa.size() * 4, cudaMemcpyHostToDevice));

        for (int split_mode = 0; split_mode < 2; ++split_mode) {
            set_env_val("STRATA_GDN_AB_SPLIT_T", split_mode ? "1" : "0");
            for (int T : ts) {
                if (split_mode == 0 && T > 8) continue;
                if (split_mode == 1 && T < 2) continue;
                const std::size_t n_out = (std::size_t) T * sh.h_v;
                std::vector<float> gate[2], beta[2];
                for (int arm = 0; arm < 2; ++arm) {
                    set_env_val("STRATA_GDN_AB_OCC16", arm == 0 ? "0" : "1");
                    CUDA_CHECK(cudaMemsetAsync(d_g, 0xff, n_out * 4, s));
                    CUDA_CHECK(cudaMemsetAsync(d_b, 0xff, n_out * 4, s));
                    for (int t0 = 0; t0 < T; t0 += kVerifyMaxT) {
                        const int nt = std::min(kVerifyMaxT, T - t0);
                        gdn_ab_multi(d_x + (std::size_t) t0 * sh.n_embd, d_wa, d_wb, d_dt, d_sa,
                                     d_g + (std::size_t) t0 * sh.h_v, d_b + (std::size_t) t0 * sh.h_v,
                                     sh.n_embd, sh.h_v, nt, s);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    gate[arm].resize(n_out);
                    beta[arm].resize(n_out);
                    CUDA_CHECK(cudaMemcpy(gate[arm].data(), d_g, n_out * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(beta[arm].data(), d_b, n_out * 4, cudaMemcpyDeviceToHost));
                }
                set_env_val("STRATA_GDN_AB_OCC16", "0");
                const DiffStats sg = compare_f32(gate[0], gate[1]);
                const DiffStats sb = compare_f32(beta[0], beta[1]);
                ++checks;
                if (sg.nonfinite || sg.bit_diffs || sb.nonfinite || sb.bit_diffs) {
                    std::fprintf(stderr, "[FAIL] gdn_ab_occ16 %s split=%d T=%d: gate_bits=%lld beta_bits=%lld\n",
                                 sh.tag, split_mode, T, sg.bit_diffs, sb.bit_diffs);
                    ++failures;
                }
            }
        }
        set_env_val("STRATA_GDN_AB_SPLIT_T", "0");
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wa)); CUDA_CHECK(cudaFree(d_wb));
        CUDA_CHECK(cudaFree(d_dt)); CUDA_CHECK(cudaFree(d_sa));
        CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_b));
    }
    if (failures == 0) {
        std::printf("[PASS] STRATA_GDN_AB_OCC16=1: %d/%d cases bit-exact 0-ULP (direct + SPLIT_T, canonical + odd tails)\n",
                    checks, checks);
    }
    return failures;
}

// =============================================================================
// 3. STRATA_GDN_STEP_VEC128=1 parity + misaligned fallback stress
// =============================================================================
int test_gdn_step_vec128(cudaStream_t s, bool sanitizer_mode) {
    constexpr int S = 128;
    constexpr int HK = 16;
    constexpr int HV = 32;
    constexpr int MAX_T = 6;
    constexpr int VALUE_DIM = S * HV;       // 4096
    constexpr int STATE_FLOATS = S * HV * S; // 524288 (2 MiB)
    constexpr int Q8_BYTES_PER_TOK = (VALUE_DIM / 32) * 36;

    std::mt19937 rng(20261220u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // Extra +8 floats on every buffer so we can shift pointers by +1 float (+4 B) to test misaligned fallback!
    const int C_aligned = S * (2 * HK + HV);       // 8192 (mult of 4)
    const int C_odd     = S * (2 * HK + HV) + 1;   // 8193 (NOT mult of 4 -> tests scalar hbuf fallback!)
    const int C_max     = C_odd;

    std::vector<float> h_state0(STATE_FLOATS + 8), h_state1(STATE_FLOATS + 8);
    std::vector<float> h_h((std::size_t) MAX_T * C_max + 8);
    std::vector<float> h_gate((std::size_t) MAX_T * HV + 8);
    std::vector<float> h_beta((std::size_t) MAX_T * HV + 8);
    std::vector<float> h_z((std::size_t) MAX_T * VALUE_DIM + 8);
    std::vector<float> h_gamma(S + 8);
    for (auto& v : h_state0) v = nd(rng) * 0.25f;
    for (auto& v : h_state1) v = nd(rng) * 0.25f;
    for (auto& v : h_h) v = nd(rng) * 0.35f;
    for (auto& v : h_gate) v = -std::fabs(nd(rng)) - 0.05f;
    for (auto& v : h_beta) v = 0.05f + 0.9f * (float) (rng() & 1023u) / 1023.0f;
    for (auto& v : h_z) v = nd(rng);
    for (auto& v : h_gamma) v = 0.5f + 0.2f * nd(rng);

    float *d_state = nullptr, *d_state_alt = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr;
    float *d_z = nullptr, *d_gamma = nullptr, *d_y = nullptr;
    void* d_xq = nullptr;
    int32_t *d_keep = nullptr, *d_parity = nullptr;
    CUDA_CHECK(cudaMalloc(&d_state, h_state0.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_state_alt, h_state1.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_h, h_h.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_beta, h_beta.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_y, ((std::size_t) MAX_T * VALUE_DIM + 8) * 4));
    CUDA_CHECK(cudaMalloc(&d_xq, (std::size_t) MAX_T * Q8_BYTES_PER_TOK));
    CUDA_CHECK(cudaMalloc(&d_keep, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_parity, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * 4, cudaMemcpyHostToDevice));

    set_env_val("STRATA_GDN_SPLIT", "0");
    set_env_val("STRATA_GDN_COMMIT_SPLIT", "0");

    int failures = 0, checks = 0;

    // 3a. Direct gdn_step_norm_multi across aligned & misaligned pointers/strides + commit/verify + Q=0/1
    struct StepCfg {
        const char* tag;
        int n_tok;
        int keep_val;     // 0 => all_out verify; >0 => commit n_keep
        int t_out_begin;
        bool with_q8;
        int ptr_shift;    // 0 => 16B aligned; 1 => +4B misaligned!
        int C;
    };
    const std::vector<StepCfg> step_cfgs = sanitizer_mode
        ? std::vector<StepCfg>{
              {"aligned_verify_T1_Q1",   1, 0, 0, true,  0, C_aligned},
              {"aligned_commit_T3_Q1",   3, 2, 0, true,  0, C_aligned},
              {"misalign_all_T2_Q1",     2, 2, 0, true,  1, C_odd},
              {"aligned_skip_out_T3_Q0", 3, 3, 2, false, 0, C_aligned},
          }
        : std::vector<StepCfg>{
              {"aligned_verify_T1_Q0",   1, 0, 0, false, 0, C_aligned},
              {"aligned_verify_T1_Q1",   1, 0, 0, true,  0, C_aligned},
              {"aligned_verify_T4_Q1",   4, 0, 0, true,  0, C_aligned},
              {"aligned_commit_T1_Q1",   1, 1, 0, true,  0, C_aligned},
              {"aligned_commit_T4_Q0",   4, 3, 0, false, 0, C_aligned},
              {"aligned_commit_T5_Q1",   5, 4, 1, true,  0, C_aligned},
              {"misalign_ptrs_T2_Q1",    2, 2, 0, true,  1, C_aligned},
              {"misalign_stride_T3_Q1",  3, 2, 0, true,  0, C_odd},
              {"misalign_both_T3_Q0",    3, 3, 1, false, 1, C_odd},
          };

    for (const StepCfg& cfg : step_cfgs) {
        if (cfg.keep_val > 0) {
            int32_t kv = cfg.keep_val;
            CUDA_CHECK(cudaMemcpy(d_keep, &kv, sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        std::vector<float> y_arm[2], st_arm[2];
        std::vector<uint8_t> xq_arm[2];
        const int n_out_toks = (cfg.keep_val > 0 ? cfg.keep_val : cfg.n_tok) - cfg.t_out_begin;
        for (int arm = 0; arm < 2; ++arm) {
            set_env_val("STRATA_GDN_STEP_VEC128", arm == 0 ? "0" : "1");
            CUDA_CHECK(cudaMemcpy(d_state, h_state0.data(), h_state0.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemsetAsync(d_y, 0x00, ((std::size_t) MAX_T * VALUE_DIM + 8) * 4, s));
            CUDA_CHECK(cudaMemsetAsync(d_xq, 0x00, (std::size_t) MAX_T * Q8_BYTES_PER_TOK, s));
            gdn_step_norm_multi(d_state + cfg.ptr_shift, d_h + cfg.ptr_shift, cfg.C,
                                d_gate, d_beta, d_z + cfg.ptr_shift, d_gamma + cfg.ptr_shift,
                                1e-6f, d_y + cfg.ptr_shift, HK, HV, cfg.n_tok,
                                cfg.keep_val > 0 ? d_keep : nullptr, s, cfg.t_out_begin,
                                cfg.with_q8 ? d_xq : nullptr);
            CUDA_CHECK(cudaStreamSynchronize(s));
            st_arm[arm].resize(STATE_FLOATS);
            y_arm[arm].resize((std::size_t) cfg.n_tok * VALUE_DIM);
            CUDA_CHECK(cudaMemcpy(st_arm[arm].data(), d_state + cfg.ptr_shift, STATE_FLOATS * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(y_arm[arm].data(), d_y + cfg.ptr_shift, y_arm[arm].size() * 4, cudaMemcpyDeviceToHost));
            if (cfg.with_q8 && n_out_toks > 0) {
                xq_arm[arm].resize((std::size_t) n_out_toks * Q8_BYTES_PER_TOK);
                CUDA_CHECK(cudaMemcpy(xq_arm[arm].data(), d_xq, xq_arm[arm].size(), cudaMemcpyDeviceToHost));
            }
        }
        set_env_val("STRATA_GDN_STEP_VEC128", "0");
        const DiffStats dy = compare_f32(y_arm[0], y_arm[1]);
        const DiffStats ds = compare_f32(st_arm[0], st_arm[1]);
        const long long dq = cfg.with_q8 && n_out_toks > 0 ? compare_bytes(xq_arm[0], xq_arm[1]) : 0;
        ++checks;
        if (dy.nonfinite || dy.bit_diffs || ds.nonfinite || ds.bit_diffs || dq) {
            std::fprintf(stderr, "[FAIL] gdn_step_vec128 %s: y_bits=%lld st_bits=%lld xq_bytes=%lld\n",
                         cfg.tag, dy.bit_diffs, ds.bit_diffs, dq);
            ++failures;
        }
    }

    // 3b. gdn_step_norm_meta (inline_commit = 0, 1, 2, AND 3 = pingpong T=1, T=2, T=3!)
    BatchStepMeta* d_meta = nullptr;
    SlotGdnPtrs* d_slot_gdn = nullptr;
    CUDA_CHECK(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));
    CUDA_CHECK(cudaMalloc(&d_slot_gdn, 4 * sizeof(SlotGdnPtrs)));

    const std::vector<int> ic_modes = {0, 1, 2, 3};
    const std::vector<int> run_ts = sanitizer_mode ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 3};
    for (int ic : ic_modes) {
        for (int rt : run_ts) {
            for (int ptr_shift = 0; ptr_shift <= (sanitizer_mode && ic != 3 ? 0 : 1); ++ptr_shift) {
                BatchStepMeta hm{};
                hm.n_runs = 2;
                hm.run_slot[0] = 0; hm.run_first[0] = 0; hm.run_ntok[0] = rt;
                hm.run_slot[1] = 1; hm.run_first[1] = rt; hm.run_ntok[1] = 1;
                hm.slot_n_tok[0] = rt;
                hm.slot_n_tok[1] = (ic == 3 && rt == 2) ? 0 : 1;  // exercise inactive slot guard in pingpong!
                hm.gdn_cur_buf[0] = 0;
                hm.gdn_cur_buf[1] = 0;
                int32_t par0 = 0;
                CUDA_CHECK(cudaMemcpy(d_parity, &par0, sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_meta, &hm, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));

                SlotGdnPtrs sg[4]{};
                sg[0].state = d_state + ptr_shift;
                sg[0].state_alt = d_state_alt + ptr_shift;
                sg[0].parity = d_parity;
                sg[1].state = d_state_alt;
                sg[1].state_alt = nullptr;
                sg[1].parity = nullptr;
                CUDA_CHECK(cudaMemcpy(d_slot_gdn, sg, 4 * sizeof(SlotGdnPtrs), cudaMemcpyHostToDevice));

                std::vector<float> y_arm[2], s0_arm[2], s1_arm[2];
                std::vector<uint8_t> xq_arm[2];
                const int tot_t = rt + 1;
                for (int arm = 0; arm < 2; ++arm) {
                    set_env_val("STRATA_GDN_STEP_VEC128", arm == 0 ? "0" : "1");
                    CUDA_CHECK(cudaMemcpy(d_state, h_state0.data(), h_state0.size() * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_state_alt, h_state1.data(), h_state1.size() * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemsetAsync(d_y, 0x00, ((std::size_t) MAX_T * VALUE_DIM + 8) * 4, s));
                    CUDA_CHECK(cudaMemsetAsync(d_xq, 0x00, (std::size_t) MAX_T * Q8_BYTES_PER_TOK, s));
                    gdn_step_norm_meta(d_meta, d_slot_gdn, d_h + ptr_shift, ptr_shift ? C_odd : C_aligned,
                                       d_gate, d_beta, d_z + ptr_shift, d_gamma + ptr_shift, 1e-6f,
                                       d_y + ptr_shift, HK, HV, nullptr, 2, s, d_xq, 0, ic, false);
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    y_arm[arm].resize((std::size_t) tot_t * VALUE_DIM);
                    s0_arm[arm].resize(STATE_FLOATS);
                    s1_arm[arm].resize(STATE_FLOATS);
                    xq_arm[arm].resize((std::size_t) tot_t * Q8_BYTES_PER_TOK);
                    CUDA_CHECK(cudaMemcpy(y_arm[arm].data(), d_y + ptr_shift, y_arm[arm].size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(s0_arm[arm].data(), d_state + ptr_shift, STATE_FLOATS * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(s1_arm[arm].data(), d_state_alt + ptr_shift, STATE_FLOATS * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(xq_arm[arm].data(), d_xq, xq_arm[arm].size(), cudaMemcpyDeviceToHost));
                }
                set_env_val("STRATA_GDN_STEP_VEC128", "0");
                const DiffStats dy = compare_f32(y_arm[0], y_arm[1]);
                const DiffStats ds0 = compare_f32(s0_arm[0], s0_arm[1]);
                const DiffStats ds1 = compare_f32(s1_arm[0], s1_arm[1]);
                const long long dq = compare_bytes(xq_arm[0], xq_arm[1]);
                ++checks;
                if (dy.nonfinite || dy.bit_diffs || ds0.nonfinite || ds0.bit_diffs ||
                    ds1.nonfinite || ds1.bit_diffs || dq) {
                    std::fprintf(stderr,
                                 "[FAIL] gdn_step_meta_vec128 ic=%d rt=%d shift=%d: y=%lld s0=%lld s1=%lld xq=%lld\n",
                                 ic, rt, ptr_shift, dy.bit_diffs, ds0.bit_diffs, ds1.bit_diffs, dq);
                    ++failures;
                }
            }
        }
    }

    CUDA_CHECK(cudaFree(d_meta)); CUDA_CHECK(cudaFree(d_slot_gdn));
    CUDA_CHECK(cudaFree(d_state)); CUDA_CHECK(cudaFree(d_state_alt));
    CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_gate)); CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_gamma)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_keep)); CUDA_CHECK(cudaFree(d_parity));

    if (failures == 0) {
        std::printf("[PASS] STRATA_GDN_STEP_VEC128=1: %d/%d cases bit-exact 0-ULP (multi/meta/pingpong + misaligned ptr/stride fallback)\n",
                    checks, checks);
    }
    return failures;
}

// =============================================================================
// 4. Cold-L2 ABBA Micro-Benchmarks on CUDA2 (--bench)
// =============================================================================
void run_cold_l2_abba_bench(cudaStream_t s) {
    L2Flusher flusher;
    flusher.init();
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto run_abba = [&](const char* label, int rounds, auto fn_a, auto fn_b) {
        // Warmup
        for (int i = 0; i < 4; ++i) { fn_a(); fn_b(); }
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<double> ta, tb;
        ta.reserve(rounds * 2);
        tb.reserve(rounds * 2);
        for (int r = 0; r < rounds; ++r) {
            const int order[4] = {0, 1, 1, 0};  // strict ABBA
            for (int k = 0; k < 4; ++k) {
                flusher.flush(s);
                CUDA_CHECK(cudaEventRecord(ev0, s));
                if (order[k] == 0) fn_a(); else fn_b();
                CUDA_CHECK(cudaEventRecord(ev1, s));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (order[k] == 0) ta.push_back((double) ms * 1000.0);
                else tb.push_back((double) ms * 1000.0);
            }
        }
        const double ma = median_ms(ta);
        const double mb = median_ms(tb);
        const double pct = (ma - mb) / ma * 100.0;
        std::printf("  [ABBA Cold-L2] %-42s  A=%7.2f us  B=%7.2f us  speedup=%5.3fx (%+6.2f%%)\n",
                    label, ma, mb, ma / std::max(mb, 1e-6), pct);
    };

    std::printf("\n=== Cold-L2 ABBA Micro-Bench (160 MiB L2 flush per launch, 15 ABBA rounds = 30 A + 30 B) ===\n");
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    // 4a. sh9 decode MoE (c=16 decode: 48 active experts, 128 routed entries across 16 tokens -> realistic hot+cold mix!)
    {
        constexpr int64_t N_EMBD = 2048, N_FF = 512;
        constexpr int N_GROUPS = 48;
        constexpr int N_TOK = 8;
        constexpr int N_ENTRIES = 64;   // 8 experts x 8 tokens (mix of hot 3..6 tok and cold 1..2 tok experts)
        std::vector<float> h_x((std::size_t) N_TOK * N_EMBD);
        for (auto& v : h_x) v = nd(rng);
        float* d_xf = nullptr; void* d_xq = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xf, h_x.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_xq, (std::size_t) N_TOK * (N_EMBD / 32) * 36u));
        CUDA_CHECK(cudaMemcpy(d_xf, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        quantize_q8_1_rows(d_xf, N_TOK, N_EMBD, d_xq, s);

        const std::size_t sh_gu_bytes = (std::size_t) N_FF * iq_row_bytes(8, N_EMBD);
        const std::size_t sh_dn_bytes = (std::size_t) N_EMBD * iq_row_bytes(8, N_FF);
        void *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_d = nullptr, *d_sh_hq = nullptr, *d_scratch = nullptr;
        float *d_out = nullptr, *d_sh_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sh_g, sh_gu_bytes));
        CUDA_CHECK(cudaMalloc(&d_sh_u, sh_gu_bytes));
        CUDA_CHECK(cudaMalloc(&d_sh_d, sh_dn_bytes));
        CUDA_CHECK(cudaMalloc(&d_sh_hq, (std::size_t) N_TOK * (N_FF / 32) * 36u));
        CUDA_CHECK(cudaMalloc(&d_scratch, native_expert_scratch_bytes(N_ENTRIES, N_FF)));
        CUDA_CHECK(cudaMalloc(&d_out, (std::size_t) N_ENTRIES * N_EMBD * 4));
        CUDA_CHECK(cudaMalloc(&d_sh_out, (std::size_t) N_TOK * N_EMBD * 4));
        CUDA_CHECK(cudaMemset(d_sh_g, 0x11, sh_gu_bytes));
        CUDA_CHECK(cudaMemset(d_sh_u, 0x11, sh_gu_bytes));
        CUDA_CHECK(cudaMemset(d_sh_d, 0x11, sh_dn_bytes));

        // Build realistic routing: first 8 groups get 4..5 entries (hot), next 24 groups get 1 entry (cold), rest 0.
        std::vector<int32_t> h_gs(N_GROUPS + 1, 0), h_dst(N_ENTRIES), h_tok(N_ENTRIES);
        int cur = 0;
        for (int g = 0; g < N_GROUPS; ++g) {
            h_gs[g] = cur;
            int cnt = (g < 8) ? 5 : (g < 32 ? 1 : 0);
            cur = std::min(N_ENTRIES, cur + cnt);
        }
        h_gs[N_GROUPS] = cur;
        for (int e = 0; e < cur; ++e) { h_dst[e] = e; h_tok[e] = e % N_TOK; }
        const int32_t h_ng = 32;

        unsigned long long* d_grp_ptr = nullptr;
        int32_t *d_gs = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
        CUDA_CHECK(cudaMalloc(&d_grp_ptr, N_GROUPS * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_gs, (N_GROUPS + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ng, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_dst, N_ENTRIES * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tok, N_ENTRIES * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dst, h_dst.data(), cur * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tok, h_tok.data(), cur * sizeof(int32_t), cudaMemcpyHostToDevice));

        struct BCase { const char* name; int ty; bool iq_sh9; bool ksc; };
        const std::vector<BCase> bcases = {
            {"sh9 IQ3_XXS(18) 32grp/64ent", 18, true,  false},
            {"sh9 IQ3_S(21)   32grp/64ent", 21, true,  false},
            {"sh9 Q3_K(11)    32grp/64ent", 11, false, true},
            {"sh9 Q2_K(10)    32grp/64ent", 10, false, true},
        };
        for (const auto& bc : bcases) {
            NativeExpertLayout L = native_expert_layout(bc.ty, bc.ty, N_EMBD, N_FF);
            uint8_t* d_pool = nullptr;
            CUDA_CHECK(cudaMalloc(&d_pool, (std::size_t) N_GROUPS * L.bytes));
            CUDA_CHECK(cudaMemset(d_pool, 0x22, (std::size_t) N_GROUPS * L.bytes));
            std::vector<unsigned long long> h_ptrs(N_GROUPS);
            for (int g = 0; g < N_GROUPS; ++g) h_ptrs[g] = reinterpret_cast<unsigned long long>(d_pool + (std::size_t) g * L.bytes);
            CUDA_CHECK(cudaMemcpy(d_grp_ptr, h_ptrs.data(), N_GROUPS * sizeof(unsigned long long), cudaMemcpyHostToDevice));

            set_env_val("STRATA_MOE_SH9", "1");
            set_env_val("STRATA_GU_NT512", "1");
            set_env_val("STRATA_EXP_MODE", "8");
            set_env_val("STRATA_IQ3_SH9", bc.iq_sh9 ? "1" : "0");
            set_env_val("STRATA_QWEN4_DECODE_MOE_KSCALAR", bc.ksc ? "1" : "0");
            run_abba(bc.name, 15,
                [&]() {
                    set_env_val("STRATA_SH9_VEC128", "0");
                    native_expert_grouped_sh9(L, d_grp_ptr, d_gs, d_ng, d_dst, d_tok, 32, cur, d_xq, d_scratch, d_out,
                                              d_sh_g, d_sh_u, d_sh_d, d_sh_hq, d_sh_out, N_TOK, s);
                },
                [&]() {
                    set_env_val("STRATA_SH9_VEC128", (bc.ty == 11 || bc.ty == 18 || bc.ty == 21) ? "1" : "2");
                    native_expert_grouped_sh9(L, d_grp_ptr, d_gs, d_ng, d_dst, d_tok, 32, cur, d_xq, d_scratch, d_out,
                                              d_sh_g, d_sh_u, d_sh_d, d_sh_hq, d_sh_out, N_TOK, s);
                });
            set_env_val("STRATA_SH9_VEC128", "0");
            CUDA_CHECK(cudaFree(d_pool));
        }

        CUDA_CHECK(cudaFree(d_xf)); CUDA_CHECK(cudaFree(d_xq));
        CUDA_CHECK(cudaFree(d_sh_g)); CUDA_CHECK(cudaFree(d_sh_u)); CUDA_CHECK(cudaFree(d_sh_d));
        CUDA_CHECK(cudaFree(d_sh_hq)); CUDA_CHECK(cudaFree(d_scratch));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_sh_out));
        CUDA_CHECK(cudaFree(d_grp_ptr)); CUDA_CHECK(cudaFree(d_gs)); CUDA_CHECK(cudaFree(d_ng));
        CUDA_CHECK(cudaFree(d_dst)); CUDA_CHECK(cudaFree(d_tok));
    }

    // 4b. gdn_ab_multi (OCC16)
    {
        constexpr int N_EMBD = 2048, HV = 32, MAX_T = 16;
        float *d_x = nullptr, *d_dt = nullptr, *d_sa = nullptr, *d_g = nullptr, *d_b = nullptr;
        uint16_t *d_wa = nullptr, *d_wb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, (std::size_t) MAX_T * N_EMBD * 4));
        CUDA_CHECK(cudaMalloc(&d_wa, (std::size_t) HV * N_EMBD * 2));
        CUDA_CHECK(cudaMalloc(&d_wb, (std::size_t) HV * N_EMBD * 2));
        CUDA_CHECK(cudaMalloc(&d_dt, HV * 4));
        CUDA_CHECK(cudaMalloc(&d_sa, HV * 4));
        CUDA_CHECK(cudaMalloc(&d_g, (std::size_t) MAX_T * HV * 4));
        CUDA_CHECK(cudaMalloc(&d_b, (std::size_t) MAX_T * HV * 4));
        CUDA_CHECK(cudaMemset(d_x, 0x3c, (std::size_t) MAX_T * N_EMBD * 4));
        CUDA_CHECK(cudaMemset(d_wa, 0x3c, (std::size_t) HV * N_EMBD * 2));
        CUDA_CHECK(cudaMemset(d_wb, 0x3c, (std::size_t) HV * N_EMBD * 2));
        CUDA_CHECK(cudaMemset(d_dt, 0x00, HV * 4));
        CUDA_CHECK(cudaMemset(d_sa, 0x00, HV * 4));

        for (int T : {1, 4, 6}) {
            set_env_val("STRATA_GDN_AB_SPLIT_T", "0");
            char buf[64];
            std::snprintf(buf, sizeof(buf), "gdn_ab_multi (direct) T=%d", T);
            run_abba(buf, 15,
                [&]() { set_env_val("STRATA_GDN_AB_OCC16", "0"); gdn_ab_multi(d_x, d_wa, d_wb, d_dt, d_sa, d_g, d_b, N_EMBD, HV, T, s); },
                [&]() { set_env_val("STRATA_GDN_AB_OCC16", "1"); gdn_ab_multi(d_x, d_wa, d_wb, d_dt, d_sa, d_g, d_b, N_EMBD, HV, T, s); });
        }
        for (int T : {2, 4, 8}) {
            set_env_val("STRATA_GDN_AB_SPLIT_T", "1");
            char buf[64];
            std::snprintf(buf, sizeof(buf), "gdn_ab_split_t (SPLIT_T=1) T=%d", T);
            run_abba(buf, 15,
                [&]() { set_env_val("STRATA_GDN_AB_OCC16", "0"); gdn_ab_multi(d_x, d_wa, d_wb, d_dt, d_sa, d_g, d_b, N_EMBD, HV, T, s); },
                [&]() { set_env_val("STRATA_GDN_AB_OCC16", "1"); gdn_ab_multi(d_x, d_wa, d_wb, d_dt, d_sa, d_g, d_b, N_EMBD, HV, T, s); });
        }
        set_env_val("STRATA_GDN_AB_SPLIT_T", "0");
        set_env_val("STRATA_GDN_AB_OCC16", "0");
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wa)); CUDA_CHECK(cudaFree(d_wb));
        CUDA_CHECK(cudaFree(d_dt)); CUDA_CHECK(cudaFree(d_sa));
        CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_b));
    }

    // 4c. gdn_step_norm_multi + gdn_step_norm_meta (c=16 slots, pingpong + general!)
    {
        constexpr int S = 128, HK = 16, HV = 32, SLOTS = 16, T_PER_SLOT = 2;
        constexpr int C = S * (2 * HK + HV);
        constexpr int VALUE_DIM = S * HV;
        constexpr int STATE_FLOATS = S * HV * S;
        constexpr int TOT_T = SLOTS * T_PER_SLOT;

        float *d_states = nullptr, *d_states_alt = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr;
        float *d_z = nullptr, *d_gamma = nullptr, *d_y = nullptr;
        void* d_xq = nullptr;
        BatchStepMeta* d_meta = nullptr;
        SlotGdnPtrs* d_sg = nullptr;
        CUDA_CHECK(cudaMalloc(&d_states, (std::size_t) SLOTS * STATE_FLOATS * 4));
        CUDA_CHECK(cudaMalloc(&d_states_alt, (std::size_t) SLOTS * STATE_FLOATS * 4));
        CUDA_CHECK(cudaMalloc(&d_h, (std::size_t) TOT_T * C * 4));
        CUDA_CHECK(cudaMalloc(&d_gate, (std::size_t) TOT_T * HV * 4));
        CUDA_CHECK(cudaMalloc(&d_beta, (std::size_t) TOT_T * HV * 4));
        CUDA_CHECK(cudaMalloc(&d_z, (std::size_t) TOT_T * VALUE_DIM * 4));
        CUDA_CHECK(cudaMalloc(&d_gamma, S * 4));
        CUDA_CHECK(cudaMalloc(&d_y, (std::size_t) TOT_T * VALUE_DIM * 4));
        CUDA_CHECK(cudaMalloc(&d_xq, (std::size_t) TOT_T * (VALUE_DIM / 32) * 36u));
        CUDA_CHECK(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));
        CUDA_CHECK(cudaMalloc(&d_sg, SLOTS * sizeof(SlotGdnPtrs)));
        CUDA_CHECK(cudaMemset(d_states, 0x3c, (std::size_t) SLOTS * STATE_FLOATS * 4));
        CUDA_CHECK(cudaMemset(d_states_alt, 0x3c, (std::size_t) SLOTS * STATE_FLOATS * 4));
        CUDA_CHECK(cudaMemset(d_h, 0x3c, (std::size_t) TOT_T * C * 4));
        CUDA_CHECK(cudaMemset(d_gate, 0x00, (std::size_t) TOT_T * HV * 4));
        CUDA_CHECK(cudaMemset(d_beta, 0x3f, (std::size_t) TOT_T * HV * 4));
        CUDA_CHECK(cudaMemset(d_z, 0x3c, (std::size_t) TOT_T * VALUE_DIM * 4));
        CUDA_CHECK(cudaMemset(d_gamma, 0x3f, S * 4));

        BatchStepMeta hm{};
        hm.n_runs = SLOTS;
        SlotGdnPtrs hsg[SLOTS]{};
        for (int i = 0; i < SLOTS; ++i) {
            hm.run_slot[i] = i;
            hm.run_first[i] = i * T_PER_SLOT;
            hm.run_ntok[i] = T_PER_SLOT;
            hm.slot_n_tok[i] = T_PER_SLOT;
            hm.gdn_cur_buf[i] = 0;
            hsg[i].state = d_states + (std::size_t) i * STATE_FLOATS;
            hsg[i].state_alt = d_states_alt + (std::size_t) i * STATE_FLOATS;
            hsg[i].parity = nullptr;
        }
        CUDA_CHECK(cudaMemcpy(d_meta, &hm, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sg, hsg, SLOTS * sizeof(SlotGdnPtrs), cudaMemcpyHostToDevice));

        set_env_val("STRATA_GDN_SPLIT", "0");
        run_abba("gdn_step_norm_multi (solo T=2, Q=1)", 15,
            [&]() { set_env_val("STRATA_GDN_STEP_VEC128", "0"); gdn_step_norm_multi(d_states, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, 2, nullptr, s, 0, d_xq); },
            [&]() { set_env_val("STRATA_GDN_STEP_VEC128", "1"); gdn_step_norm_multi(d_states, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, 2, nullptr, s, 0, d_xq); });

        run_abba("gdn_step_norm_meta (c=16 T=2 ic=0 Q=1)", 15,
            [&]() { set_env_val("STRATA_GDN_STEP_VEC128", "0"); gdn_step_norm_meta(d_meta, d_sg, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, nullptr, SLOTS, s, d_xq, 0, 0, false); },
            [&]() { set_env_val("STRATA_GDN_STEP_VEC128", "1"); gdn_step_norm_meta(d_meta, d_sg, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, nullptr, SLOTS, s, d_xq, 0, 0, false); });

        run_abba("gdn_step_norm_meta (c=16 T=2 pingpong)", 15,
            [&]() { set_env_val("STRATA_GDN_STEP_VEC128", "0"); gdn_step_norm_meta(d_meta, d_sg, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, nullptr, SLOTS, s, d_xq, 0, 3, false); },
            [&]() { set_env_val("STRATA_GDN_STEP_VEC128", "1"); gdn_step_norm_meta(d_meta, d_sg, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, nullptr, SLOTS, s, d_xq, 0, 3, false); });

        set_env_val("STRATA_GDN_STEP_VEC128", "0");
        CUDA_CHECK(cudaFree(d_states)); CUDA_CHECK(cudaFree(d_states_alt));
        CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_gate)); CUDA_CHECK(cudaFree(d_beta));
        CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_gamma)); CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_meta)); CUDA_CHECK(cudaFree(d_sg));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

}  // namespace

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool bench_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        if (std::strcmp(argv[i], "--bench") == 0) bench_mode = true;
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("[SKIP] No CUDA device available.\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("decode_vec128_occ16_parity on %s (sm_%d%d, sanitizer=%d, bench=%d)\n",
                prop.name, prop.major, prop.minor, (int) sanitizer_mode, (int) bench_mode);

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));

    int fails = 0;
    fails += test_sh9_vec128(s, sanitizer_mode);
    fails += test_gdn_ab_occ16(s, sanitizer_mode);
    fails += test_gdn_step_vec128(s, sanitizer_mode);

    if (bench_mode && fails == 0) {
        run_cold_l2_abba_bench(s);
    }

    CUDA_CHECK(cudaStreamDestroy(s));
    if (fails != 0) {
        std::fprintf(stderr, "decode_vec128_occ16_parity: %d FAILURE(S)\n", fails);
        return 1;
    }
    std::printf("decode_vec128_occ16_parity: ALL PASS\n");
    return 0;
}

#else
int main() {
    std::printf("[SKIP] decode_vec128_occ16_parity requires STRATA_Q4_OPT.\n");
    return 77;
}
#endif
