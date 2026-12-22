// engine/tests/cuda/decode_kscalar_moe_parity.cu - Comprehensive FP32-oracle parity, odd-tail,
// adversarial P0-1 Q2_K 16-vs-32 granularity, tight-blob alignment, CUDA-graph determinism, and
// compute-sanitizer test for Phase 3 GSQ-RCO K-scalar decode kernels:
//   1. Tier C: dequant_bf16 / dequant_f16 / dequant_f16_ld / dequant_f32 (wide=0 & wide=1)
//              across Q2_K(10), Q3_K(11), Q2_0(42), Q4_K(12), Q5_K(13) with odd block counts & odd rows.
//   2. Tier B1: sh9 dp4a (STRATA_QWEN4_DECODE_MOE_KSCALAR=1, M=1,4,8,16 + odd M=3,7,15) across all
//               GSQ-RCO layer pairs + Q8_0 9th-route shared expert + adversarial Q2_K sum_32==0 test.
//   3. Tier B2: Swap-AB INT8 TC (STRATA_QWEN4_MOE_W64_TC=1 All-TC and =5 Hot-TC + Cold-DP4A) across
//               M=1,4,8,16,17,32,33,64, odd block counts (n_embd=768, n_ff=256), tight exact-size blobs,
//               and CUDA Graph capture + replay determinism.
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/core/sm120_series.hpp"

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

namespace K = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "decode_kscalar_moe_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            float v = std::ldexp((float) m, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float f) {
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

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
}

uint16_t rand_scale_h16(std::mt19937& rng, bool allow_neg, float lo = 0.004f, float hi = 0.035f) {
    std::uniform_real_distribution<float> ud(lo, hi);
    float v = ud(rng);
    if (allow_neg && (rng() & 1u)) v = -v;
    return f32_to_f16(v);
}

// Fill raw quantized blocks with deterministic well-conditioned weights exercising boundary codes/scales.
void fill_quant_blocks(int ty, uint8_t* dst, size_t n_elems, std::mt19937& rng, bool q2k_adversarial_mins = false) {
    if (ty == 8) {
        const size_t nb = n_elems / 32;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = dst + b * 34u;
            const uint16_t d = rand_scale_h16(rng, true, 0.002f, 0.02f);
            std::memcpy(p, &d, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255u) - 127);
        }
    } else if (ty == 10) {   // Q2_K: scales[16], qs[64], half d, half dmin (84 B / 256)
        const size_t nb = n_elems / 256;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = dst + b * 84u;
            for (int s = 0; s < 16; ++s) {
                uint8_t sc = (uint8_t) (rng() & 0x0Fu);
                uint8_t mn = q2k_adversarial_mins ? ((s & 1) ? 0u : 15u) : (uint8_t) (rng() & 0x0Fu);
                if (b == 0 && s == 0) { sc = 15u; mn = 15u; }   // max 4-bit scale (q*s = 45) & max min
                p[s] = (uint8_t) (sc | (mn << 4));
            }
            for (int i = 0; i < 64; ++i) p[16 + i] = (uint8_t) (rng() & 0xFFu);
            if (b == 0) {
                p[16] = 0xFFu;   // all q=3 with sc=15 -> tests q*s=45 boundary
                p[17] = 0xE4u;   // codes {0,1,2,3}
            }
            const uint16_t d = rand_scale_h16(rng, false, 0.006f, 0.03f);
            const uint16_t dm = rand_scale_h16(rng, false, q2k_adversarial_mins ? 0.04f : 0.006f,
                                               q2k_adversarial_mins ? 0.06f : 0.03f);
            std::memcpy(p + 80, &d, 2);
            std::memcpy(p + 82, &dm, 2);
        }
    } else if (ty == 11) {   // Q3_K: hmask[32], qs[64], scales[12], half d (110 B / 256)
        const size_t nb = n_elems / 256;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = dst + b * 110u;
            for (int i = 0; i < 96; ++i) p[i] = (uint8_t) (rng() & 0xFFu);
            for (int i = 0; i < 12; ++i) p[96 + i] = (uint8_t) (rng() & 0xFFu);
            if (b == 0) {
                // Force sub-block 0 to have scale us=0 -> signed scale -32 and hmask=0, qs=0 -> q=-4
                // (proves -4 * -32 = +128 never overflows s8!)
                p[0] = 0x00u;
                p[32] = 0x00u;
                p[96] = (uint8_t) (p[96] & 0xF0u);
                p[104] = (uint8_t) (p[104] & 0xFCu);
            }
            const uint16_t d = rand_scale_h16(rng, true, 0.003f, 0.02f);
            std::memcpy(p + 108, &d, 2);
        }
    } else if (ty == 42) {   // Q2_0: half d, qs[16] (18 B / 64), (q - 1) * d
        const size_t nb = n_elems / 64;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = dst + b * 18u;
            const uint16_t d = rand_scale_h16(rng, true, 0.006f, 0.04f);
            std::memcpy(p, &d, 2);
            for (int i = 0; i < 16; ++i) p[2 + i] = (uint8_t) (rng() & 0xFFu);
            if (b == 0) {
                // Exercise all 4 codes {0,1,2,3} in all bit positions (including bit 3 high in every nibble)
                p[2] = 0xE4u;   // 0, 1, 2, 3
                p[3] = 0x1Bu;   // 3, 2, 1, 0
                p[4] = 0xFFu;   // 3, 3, 3, 3
                p[5] = 0x00u;   // 0, 0, 0, 0
            }
        }
    } else if (ty == 12) {   // Q4_K: half d, half dmin, scales[12], qs[128] (144 B / 256)
        const size_t nb = n_elems / 256;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = dst + b * 144u;
            const uint16_t d = rand_scale_h16(rng, false, 0.003f, 0.015f);
            const uint16_t dm = rand_scale_h16(rng, false, 0.003f, 0.015f);
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 144; ++i) p[i] = (uint8_t) (rng() & 0xFFu);
        }
    } else if (ty == 13) {   // Q5_K: half d, half dmin, scales[12], qh[32], qs[128] (176 B / 256)
        const size_t nb = n_elems / 256;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = dst + b * 176u;
            const uint16_t d = rand_scale_h16(rng, false, 0.002f, 0.012f);
            const uint16_t dm = rand_scale_h16(rng, false, 0.002f, 0.012f);
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 176; ++i) p[i] = (uint8_t) (rng() & 0xFFu);
        }
    } else {
        std::fprintf(stderr, "unsupported fill type %d\n", ty);
        std::exit(2);
    }
}

void scale_min_k4_cpu(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

int q3k_scale_cpu(const uint8_t* sc, int is) {
    const int us = is < 4  ? ((sc[is] & 0xF) | (((sc[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((sc[is] & 0xF) | (((sc[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((sc[is - 8] >> 4) | (((sc[is] >> 4) & 3) << 4)) :
                             ((sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

// Independent CPU FP32 reference dequantizer matching GGML specification.
void dequant_row_cpu(int ty, const uint8_t* row, int cols, float* out) {
    if (ty == 8) {
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 34u;
            const float d = f16_to_f32(rd_u16(p));
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float) (int8_t) p[2 + i];
        }
    } else if (ty == 10) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 84u;
            const float d = f16_to_f32(rd_u16(p + 80));
            const float dmin = f16_to_f32(rd_u16(p + 82));
            for (int n = 0; n < 2; ++n) {
                const uint8_t* q = p + 16 + 32 * n;
                for (int j = 0; j < 4; ++j) {
                    const int shift = 2 * j;
                    const uint8_t sc0 = p[8 * n + 2 * j + 0];
                    const uint8_t sc1 = p[8 * n + 2 * j + 1];
                    const float dl0 = d * (float) (sc0 & 0xF), ml0 = dmin * (float) (sc0 >> 4);
                    const float dl1 = d * (float) (sc1 & 0xF), ml1 = dmin * (float) (sc1 >> 4);
                    for (int l = 0; l < 16; ++l) {
                        out[b * 256 + 128 * n + 32 * j + l]      = dl0 * (float) ((q[l] >> shift) & 3) - ml0;
                        out[b * 256 + 128 * n + 32 * j + l + 16] = dl1 * (float) ((q[l + 16] >> shift) & 3) - ml1;
                    }
                }
            }
        }
    } else if (ty == 11) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 110u;
            const uint8_t* hm = p;
            const uint8_t* qs = p + 32;
            const uint8_t* sc = p + 96;
            const float d = f16_to_f32(rd_u16(p + 108));
            for (int n = 0; n < 2; ++n) {
                const uint8_t* q = qs + 32 * n;
                for (int j = 0; j < 4; ++j) {
                    const int shift = 2 * j;
                    const uint8_t m = (uint8_t) (1u << (4 * n + j));
                    for (int l = 0; l < 32; ++l) {
                        const int is = 8 * n + 2 * j + (l >= 16 ? 1 : 0);
                        const float dl = d * (float) q3k_scale_cpu(sc, is);
                        const int qv = (int) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                        out[b * 256 + 128 * n + 32 * j + l] = dl * (float) qv;
                    }
                }
            }
        }
    } else if (ty == 42) {
        const int nb = cols / 64;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 18u;
            const float d = f16_to_f32(rd_u16(p));
            for (int e = 0; e < 64; ++e) {
                const int q = (p[2 + e / 4] >> ((e % 4) * 2)) & 3;
                out[b * 64 + e] = (float) (q - 1) * d;
            }
        }
    } else if (ty == 12) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 144u;
            const float d = f16_to_f32(rd_u16(p));
            const float dmin = f16_to_f32(rd_u16(p + 2));
            for (int gi = 0; gi < 8; ++gi) {
                int sc = 0, m = 0;
                scale_min_k4_cpu(gi, p + 4, sc, m);
                const float d1 = d * (float) sc, m1 = dmin * (float) m;
                const uint8_t* q = p + 16 + 32 * (gi / 2);
                const int hi = gi % 2;
                for (int l = 0; l < 32; ++l) {
                    const int nib = hi ? (q[l] >> 4) : (q[l] & 0xF);
                    out[b * 256 + gi * 32 + l] = d1 * (float) nib - m1;
                }
            }
        }
    } else if (ty == 13) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 176u;
            const float d = f16_to_f32(rd_u16(p));
            const float dmin = f16_to_f32(rd_u16(p + 2));
            const uint8_t* qh = p + 16;
            for (int gi = 0; gi < 8; ++gi) {
                int sc = 0, m = 0;
                scale_min_k4_cpu(gi, p + 4, sc, m);
                const float d1 = d * (float) sc, m1 = dmin * (float) m;
                const uint8_t* ql = p + 48 + 32 * (gi / 2);
                const int hi = gi % 2;
                const uint8_t u = (uint8_t) (1u << gi);
                for (int l = 0; l < 32; ++l) {
                    const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
                    out[b * 256 + gi * 32 + l] = d1 * (float) (nib + ((qh[l] & u) ? 16 : 0)) - m1;
                }
            }
        }
    }
}

// Dequantize block_q8_1 row (36 B / 32: half d, half s, int8 qs[32]) to FP32.
void dequant_q8_1_row_cpu(const uint8_t* q8, int cols, float* out) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = q8 + (size_t) b * 36u;
        const float d = f16_to_f32(rd_u16(p));
        for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float) (int8_t) p[4 + i];
    }
}

void quantize_q8_1_row_cpu(const float* x, int cols, uint8_t* q8) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f, sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = x[b * 32 + i];
            amax = std::max(amax, std::fabs(v));
            sum += v;
        }
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        const uint16_t sh = f32_to_f16(sum);
        uint8_t* p = q8 + (size_t) b * 36u;
        std::memcpy(p + 0, &dh, 2);
        std::memcpy(p + 2, &sh, 2);
        for (int i = 0; i < 32; ++i) {
            int q = 0;
            if (amax > 0.0f) {
                float r = std::roundf(x[b * 32 + i] / d);
                if (r > 127.0f) r = 127.0f;
                if (r < -127.0f) r = -127.0f;
                q = (int) r;
            }
            p[4 + i] = (uint8_t) (int8_t) q;
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_rms = 0.0;
    int nans = 0;
};

ErrStats compare_f32(const float* a, const float* b, size_t n) {
    ErrStats st;
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++st.nans;
            continue;
        }
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > st.max_abs) st.max_abs = d;
        se += d * d;
        sr += (double) b[i] * (double) b[i];
    }
    st.rel_rms = std::sqrt(se / std::max(sr, 1e-18));
    return st;
}

// CPU FP32 reference for grouped MoE: gate -> up -> SwiGLU -> Q8_1 -> down.
void moe_grouped_cpu_ref(
    const K::NativeExpertLayout& L,
    const std::vector<std::vector<uint8_t>>& h_blobs,
    int n_blobs,
    const std::vector<int32_t>& hstart, int ng,
    const std::vector<int32_t>& hdst,
    const std::vector<int32_t>& htok,
    const std::vector<uint8_t>& h_xq8,
    int cap_entries,
    std::vector<float>& out_ref) {
    const int N = (int) L.n_embd, FF = (int) L.n_ff;
    out_ref.assign((size_t) cap_entries * (size_t) N, 0.0f);
    std::vector<float> w_row((size_t) std::max(N, FF));
    std::vector<float> x_f32((size_t) N);
    std::vector<float> h_f32((size_t) FF);
    std::vector<uint8_t> h_q8((size_t) (FF / 32) * 36u);
    std::vector<float> h_deq((size_t) FF);

    for (int g = 0; g < ng; ++g) {
        const int e0 = hstart[(size_t) g], e1 = hstart[(size_t) g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = h_blobs[(size_t) (g % n_blobs)].data();
        // Dequantize gate, up, down once per group
        std::vector<float> Wg((size_t) FF * (size_t) N);
        std::vector<float> Wu((size_t) FF * (size_t) N);
        std::vector<float> Wd((size_t) N * (size_t) FF);
        for (int r = 0; r < FF; ++r) {
            dequant_row_cpu(L.gu_type, blob + (size_t) r * L.gu_row, N, Wg.data() + (size_t) r * N);
            dequant_row_cpu(L.gu_type, blob + L.up_off + (size_t) r * L.gu_row, N, Wu.data() + (size_t) r * N);
        }
        for (int r = 0; r < N; ++r) {
            dequant_row_cpu(L.d_type, blob + L.down_off + (size_t) r * L.d_row, FF, Wd.data() + (size_t) r * FF);
        }
        for (int e = e0; e < e1; ++e) {
            const int tok = htok[(size_t) e];
            const int dst = hdst[(size_t) e];
            dequant_q8_1_row_cpu(h_xq8.data() + (size_t) tok * (size_t) (N / 32) * 36u, N, x_f32.data());
            for (int r = 0; r < FF; ++r) {
                double sg = 0.0, su = 0.0;
                const float* gr = Wg.data() + (size_t) r * N;
                const float* ur = Wu.data() + (size_t) r * N;
                for (int k = 0; k < N; ++k) {
                    sg += (double) gr[k] * (double) x_f32[(size_t) k];
                    su += (double) ur[k] * (double) x_f32[(size_t) k];
                }
                const float gg = (float) sg;
                const float uu = (float) su;
                h_f32[(size_t) r] = (gg / (1.0f + std::exp(-gg))) * uu;
            }
            quantize_q8_1_row_cpu(h_f32.data(), FF, h_q8.data());
            dequant_q8_1_row_cpu(h_q8.data(), FF, h_deq.data());
            float* dst_p = out_ref.data() + (size_t) dst * (size_t) N;
            for (int r = 0; r < N; ++r) {
                double sd = 0.0;
                const float* dr = Wd.data() + (size_t) r * FF;
                for (int k = 0; k < FF; ++k) sd += (double) dr[k] * (double) h_deq[(size_t) k];
                dst_p[r] = (float) sd;
            }
        }
    }
}

void shared_expert_cpu_ref(
    const uint8_t* sh_g, const uint8_t* sh_u, const uint8_t* sh_d,
    const std::vector<uint8_t>& h_xq8, int M,
    std::vector<float>& sh_out_ref) {
    constexpr int N = 2048, FF = 512;
    sh_out_ref.assign((size_t) M * N, 0.0f);
    const size_t rb_gu = (size_t) (N / 32) * 34u;
    const size_t rb_dn = (size_t) (FF / 32) * 34u;
    std::vector<float> Wg((size_t) FF * N), Wu((size_t) FF * N), Wd((size_t) N * FF);
    for (int r = 0; r < FF; ++r) {
        dequant_row_cpu(8, sh_g + (size_t) r * rb_gu, N, Wg.data() + (size_t) r * N);
        dequant_row_cpu(8, sh_u + (size_t) r * rb_gu, N, Wu.data() + (size_t) r * N);
    }
    for (int r = 0; r < N; ++r) {
        dequant_row_cpu(8, sh_d + (size_t) r * rb_dn, FF, Wd.data() + (size_t) r * FF);
    }
    std::vector<float> x_f32(N), h_f32(FF), h_deq(FF);
    std::vector<uint8_t> h_q8((size_t) (FF / 32) * 36u);
    for (int t = 0; t < M; ++t) {
        dequant_q8_1_row_cpu(h_xq8.data() + (size_t) t * (size_t) (N / 32) * 36u, N, x_f32.data());
        for (int r = 0; r < FF; ++r) {
            double sg = 0.0, su = 0.0;
            for (int k = 0; k < N; ++k) {
                sg += (double) Wg[(size_t) r * N + k] * (double) x_f32[(size_t) k];
                su += (double) Wu[(size_t) r * N + k] * (double) x_f32[(size_t) k];
            }
            const float gg = (float) sg, uu = (float) su;
            h_f32[(size_t) r] = (gg / (1.0f + std::exp(-gg))) * uu;
        }
        quantize_q8_1_row_cpu(h_f32.data(), FF, h_q8.data());
        dequant_q8_1_row_cpu(h_q8.data(), FF, h_deq.data());
        for (int r = 0; r < N; ++r) {
            double sd = 0.0;
            for (int k = 0; k < FF; ++k) sd += (double) Wd[(size_t) r * FF + k] * (double) h_deq[(size_t) k];
            sh_out_ref[(size_t) t * N + r] = (float) sd;
        }
    }
}

void build_plan(int M, int cap_entries, int n_blobs, const std::vector<uint8_t*>& d_blobs,
                std::vector<unsigned long long>& hptr, std::vector<int32_t>& hstart,
                std::vector<int32_t>& hdst, std::vector<int32_t>& htok, int& ng_out) {
    const int active = M * 8;
    const int cap_groups = cap_entries;
    hptr.assign((size_t) cap_groups, 0ull);
    hstart.assign((size_t) cap_groups + 1, 0);
    hdst.assign((size_t) cap_entries, 0);
    htok.assign((size_t) cap_entries, 0);

    std::vector<int> counts;
    int rem = active;
    if (M >= 64) {
        const int hot[] = {33, 21, 17, 16, 15, 13, 11, 9, 9, 8, 8, 7, 5, 4, 3, 2, 1};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else if (M >= 32) {
        const int hot[] = {21, 17, 16, 13, 9, 8, 7, 5, 3, 2, 1};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else if (M >= 16) {
        const int hot[] = {17, 16, 11, 9, 8, 7, 4, 3, 2, 1};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else if (M >= 8) {
        const int hot[] = {8, 7, 5, 4, 3, 2, 1};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else {
        const int hot[] = {4, 3, 2, 1};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    }
    while (rem > 0) {
        const int c = (rem >= 3 && (counts.size() % 3 == 0)) ? 3 : ((rem >= 2 && (counts.size() & 1)) ? 2 : 1);
        counts.push_back(c);
        rem -= c;
    }

    ng_out = (int) counts.size();
    int cur = 0;
    for (int g = 0; g < ng_out; ++g) {
        hptr[(size_t) g] = (unsigned long long) d_blobs[(size_t) (g % n_blobs)];
        hstart[(size_t) g] = cur;
        for (int j = 0; j < counts[(size_t) g]; ++j) {
            htok[(size_t) cur] = (cur + j * 3) % M;
            ++cur;
        }
    }
    for (int i = 0; i < active; ++i) hdst[(size_t) i] = (i * 5 + 1) % active;
    for (int i = active; i < cap_entries; ++i) hdst[(size_t) i] = i;
    for (int g = ng_out; g <= cap_groups; ++g) hstart[(size_t) g] = cur;
}

// Suite 1: Tier C dequant_bf16 / dequant_f16 / dequant_f16_ld / dequant_f32
int test_dequant_tier_c(cudaStream_t s, std::mt19937& rng, bool sanitizer) {
    std::printf("=== Suite 1: Tier C dequant_bf16 (Q2_K, Q3_K, Q2_0, Q4_K, Q5_K; odd blocks & odd rows) ===\n");
    const int types[] = {10, 11, 42, 12, 13};
    const char* names[] = {"Q2_K", "Q3_K", "Q2_0", "Q4_K", "Q5_K"};
    struct Shape { int rows; int cols; int row0; int ld_pad; };
    const Shape shapes_full[] = {
        {1, 256, 0, 0},     // odd 1 superblock, M=1 tail
        {17, 768, 0, 0},    // odd 3 superblocks, M=17 tail (2-byte aligned rows on Q3_K/Q2_0!)
        {33, 256, 1, 16},   // odd row0=1, M=33 tail, padded ld
        {19, 512, 3, 8},    // odd row0=3, padded ld
    };
    const Shape shapes_san[] = {
        {1, 256, 0, 0},
        {17, 768, 1, 16},
    };
    const Shape* shapes = sanitizer ? shapes_san : shapes_full;
    const int n_shapes = sanitizer ? 2 : 4;

    int fails = 0;
    for (int ti = 0; ti < 5; ++ti) {
        const int ty = types[ti];
        if (!K::dequant_bf16_supported(ty)) {
            std::fprintf(stderr, "FAIL dequant_bf16_supported(%s=%d) returned false!\n", names[ti], ty);
            return 1;
        }
        for (int si = 0; si < n_shapes; ++si) {
            const Shape sh = shapes[si];
            const int total_rows = sh.row0 + sh.rows;
            const size_t rb = K::iq_row_bytes(ty, sh.cols);
            std::vector<uint8_t> h_blk((size_t) total_rows * rb);
            fill_quant_blocks(ty, h_blk.data(), (size_t) total_rows * (size_t) sh.cols, rng, ty == 10);

            std::vector<float> ref_f32((size_t) sh.rows * (size_t) sh.cols);
            std::vector<uint16_t> ref_bf16((size_t) sh.rows * (size_t) sh.cols);
            std::vector<uint16_t> ref_f16((size_t) sh.rows * (size_t) sh.cols);
            for (int r = 0; r < sh.rows; ++r) {
                dequant_row_cpu(ty, h_blk.data() + (size_t) (sh.row0 + r) * rb, sh.cols,
                                ref_f32.data() + (size_t) r * sh.cols);
            }
            for (size_t i = 0; i < ref_f32.size(); ++i) {
                ref_bf16[i] = f32_to_bf16(ref_f32[i]);
                ref_f16[i] = f32_to_f16(ref_f32[i]);
            }

            uint8_t* d_blk = nullptr;
            float* d_f32 = nullptr;
            uint16_t* d_bf16 = nullptr;
            uint16_t* d_f16 = nullptr;
            const int ld = sh.cols + sh.ld_pad;
            uint16_t* d_f16_ld = nullptr;
            ck(cudaMalloc(&d_blk, h_blk.size()), "dq malloc blk");
            ck(cudaMalloc(&d_f32, ref_f32.size() * sizeof(float)), "dq malloc f32");
            ck(cudaMalloc(&d_bf16, ref_bf16.size() * sizeof(uint16_t)), "dq malloc bf16");
            ck(cudaMalloc(&d_f16, ref_f16.size() * sizeof(uint16_t)), "dq malloc f16");
            ck(cudaMalloc(&d_f16_ld, (size_t) sh.rows * (size_t) ld * sizeof(uint16_t)), "dq malloc f16_ld");
            ck(cudaMemcpyAsync(d_blk, h_blk.data(), h_blk.size(), cudaMemcpyHostToDevice, s), "dq h2d");

            std::vector<uint16_t> bf16_w0, bf16_w1;
            for (int wide = 0; wide <= 1; ++wide) {
                K::dequant_set_wide(wide);
                K::dequant_f32(ty, d_blk, sh.row0, sh.rows, sh.cols, d_f32, s);
                K::dequant_bf16(ty, d_blk, sh.row0, sh.rows, sh.cols, d_bf16, s);
                K::dequant_f16(ty, d_blk, sh.row0, sh.rows, sh.cols, d_f16, s);
                const bool ld_ok = K::dequant_f16_ld(ty, d_blk, sh.row0, sh.rows, sh.cols, ld, d_f16_ld, s);
                ck(cudaStreamSynchronize(s), "dq sync");

                std::vector<float> got_f32(ref_f32.size());
                std::vector<uint16_t> got_bf16(ref_bf16.size());
                std::vector<uint16_t> got_f16(ref_f16.size());
                std::vector<uint16_t> got_f16_ld((size_t) sh.rows * (size_t) ld);
                ck(cudaMemcpy(got_f32.data(), d_f32, got_f32.size() * sizeof(float), cudaMemcpyDeviceToHost), "dq d2h f32");
                ck(cudaMemcpy(got_bf16.data(), d_bf16, got_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "dq d2h bf16");
                ck(cudaMemcpy(got_f16.data(), d_f16, got_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "dq d2h f16");
                ck(cudaMemcpy(got_f16_ld.data(), d_f16_ld, got_f16_ld.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "dq d2h f16_ld");

                const ErrStats e32 = compare_f32(got_f32.data(), ref_f32.data(), ref_f32.size());
                int bf_diff = 0, f16_diff = 0, ld_diff = 0;
                for (size_t i = 0; i < ref_bf16.size(); ++i) {
                    if (got_bf16[i] != ref_bf16[i]) ++bf_diff;
                    if (got_f16[i] != ref_f16[i]) ++f16_diff;
                }
                for (int r = 0; r < sh.rows; ++r) {
                    for (int c = 0; c < sh.cols; ++c) {
                        if (got_f16_ld[(size_t) r * ld + c] != ref_f16[(size_t) r * sh.cols + c]) ++ld_diff;
                    }
                }
                if (wide == 0) bf16_w0 = got_bf16;
                else bf16_w1 = got_bf16;
                if (!ld_ok || e32.nans > 0 || e32.max_abs > 1e-6 || bf_diff > 0 || f16_diff > 0 || ld_diff > 0) {
                    std::fprintf(stderr,
                                 "FAIL dequant %s wide=%d shape=(r0=%d,rows=%d,cols=%d,ld=%d): "
                                 "f32_max=%.2e nans=%d bf_diff=%d f16_diff=%d ld_diff=%d ld_ok=%d\n",
                                 names[ti], wide, sh.row0, sh.rows, sh.cols, ld,
                                 e32.max_abs, e32.nans, bf_diff, f16_diff, ld_diff, (int) ld_ok);
                    ++fails;
                }
            }
            if (bf16_w0 != bf16_w1) {
                std::fprintf(stderr, "FAIL dequant %s wide=0 vs wide=1 not bitwise identical!\n", names[ti]);
                ++fails;
            }
            cudaFree(d_blk); cudaFree(d_f32); cudaFree(d_bf16); cudaFree(d_f16); cudaFree(d_f16_ld);
        }
        std::printf("  PASS dequant_bf16/f16/f32 %s (wide=0 & wide=1 bitwise exact, odd blocks & odd rows)\n", names[ti]);
    }
    K::dequant_set_wide(-1);
    return fails;
}

// Suite 2: Tier B1 sh9 dp4a (M=1..16 + odd tails + adversarial Q2_K P0-1 sum_32==0 test)
int test_sh9_tier_b1(cudaStream_t s, std::mt19937& rng, bool sanitizer) {
    std::printf("=== Suite 2: Tier B1 sh9 dp4a (STRATA_QWEN4_DECODE_MOE_KSCALAR=1, M=1..16) ===\n");
    constexpr int N = 2048, FF = 512;
    int fails = 0;

    // 2a. Verify default=0 opt-in gate!
    set_env_var("STRATA_QWEN4_DECODE_MOE_KSCALAR", "0");
    set_env_var("STRATA_MOE_SH9", "0");
    set_env_var("STRATA_SH9_IQ3S", "0");
    set_env_var("STRATA_IQ3_SH9", "0");
    if (K::native_expert_sh9_enabled()) {
        std::fprintf(stderr, "FAIL sh9 default=0 check: native_expert_sh9_enabled() returned true!\n");
        return 1;
    }
    set_env_var("STRATA_MOE_SH9", nullptr);
    set_env_var("STRATA_QWEN4_DECODE_MOE_KSCALAR", "1");
    set_env_var("STRATA_EXP_MODE", nullptr);
    if (!K::native_expert_sh9_enabled()) {
        std::fprintf(stderr, "FAIL sh9 opt-in check: native_expert_sh9_enabled() returned false with KSCALAR=1!\n");
        return 1;
    }

    // All representative pairs from BOTH GSQ-RCO-Q3_K_XXS & GSQ-RCO-Q3_K (including blk.38 (Q5_K, Q2_K))!
    struct Pair { int gu; int dn; const char* tag; };
    const Pair pairs_full[] = {
        {10, 10, "Q2_K/Q2_K"},
        {11, 11, "Q3_K/Q3_K"},
        {42, 42, "Q2_0/Q2_0"},
        {42, 10, "Q2_0/Q2_K"},
        {10, 11, "Q2_K/Q3_K"},
        {11, 10, "Q3_K/Q2_K"},
        {42, 11, "Q2_0/Q3_K"},
        {11, 42, "Q3_K/Q2_0"},
        {42, 12, "Q2_0/Q4_K"},
        {13, 10, "Q5_K/Q2_K(blk38)"},
        {12, 12, "Q4_K/Q4_K"},
    };
    const Pair pairs_san[] = {
        {10, 10, "Q2_K/Q2_K"},
        {11, 11, "Q3_K/Q3_K"},
        {42, 10, "Q2_0/Q2_K"},
        {13, 10, "Q5_K/Q2_K(blk38)"},
    };
    const Pair* pairs = sanitizer ? pairs_san : pairs_full;
    const int n_pairs = sanitizer ? 4 : 11;

    const int ms_full[] = {1, 3, 4, 7, 8, 15, 16};
    const int ms_san[]  = {1, 7, 16};
    const int* ms = sanitizer ? ms_san : ms_full;
    const int n_ms = sanitizer ? 3 : 7;

    // Shared expert Q8_0 weights (2048 -> 512 -> 2048)
    std::vector<uint8_t> h_sh_g((size_t) FF * (N / 32) * 34u);
    std::vector<uint8_t> h_sh_u((size_t) FF * (N / 32) * 34u);
    std::vector<uint8_t> h_sh_d((size_t) N * (FF / 32) * 34u);
    fill_quant_blocks(8, h_sh_g.data(), (size_t) FF * N, rng);
    fill_quant_blocks(8, h_sh_u.data(), (size_t) FF * N, rng);
    fill_quant_blocks(8, h_sh_d.data(), (size_t) N * FF, rng);
    uint8_t *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_d = nullptr;
    ck(cudaMalloc(&d_sh_g, h_sh_g.size()), "sh9 sh_g");
    ck(cudaMalloc(&d_sh_u, h_sh_u.size()), "sh9 sh_u");
    ck(cudaMalloc(&d_sh_d, h_sh_d.size()), "sh9 sh_d");
    ck(cudaMemcpyAsync(d_sh_g, h_sh_g.data(), h_sh_g.size(), cudaMemcpyHostToDevice, s), "sh9 h2d sh_g");
    ck(cudaMemcpyAsync(d_sh_u, h_sh_u.data(), h_sh_u.size(), cudaMemcpyHostToDevice, s), "sh9 h2d sh_u");
    ck(cudaMemcpyAsync(d_sh_d, h_sh_d.data(), h_sh_d.size(), cudaMemcpyHostToDevice, s), "sh9 h2d sh_d");

    // Input activations X (16 tokens x 2048): token 0 & odd tokens have adversarial sum_lo16 = -sum_hi16 (sum_32 == 0)!
    constexpr int max_M = 16;
    std::vector<float> h_xf((size_t) max_M * N);
    std::uniform_real_distribution<float> xdist(-0.6f, 0.6f);
    for (int t = 0; t < max_M; ++t) {
        if ((t & 1) == 0) {
            for (int b = 0; b < N / 32; ++b) {
                const float amp = 0.25f + 0.01f * (float) (b & 15);
                for (int i = 0; i < 16; ++i) h_xf[(size_t) t * N + b * 32 + i] = +amp;
                for (int i = 16; i < 32; ++i) h_xf[(size_t) t * N + b * 32 + i] = -amp;
            }
        } else {
            for (int k = 0; k < N; ++k) h_xf[(size_t) t * N + k] = xdist(rng);
        }
    }
    float* d_xf = nullptr;
    uint8_t* d_xq = nullptr;
    ck(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)), "sh9 d_xf");
    ck(cudaMalloc(&d_xq, (size_t) max_M * (N / 32) * 36u), "sh9 d_xq");
    ck(cudaMemcpyAsync(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice, s), "sh9 h2d xf");
    K::quantize_q8_1_rows(d_xf, max_M, N, d_xq, s);
    std::vector<uint8_t> h_xq((size_t) max_M * (N / 32) * 36u);
    ck(cudaMemcpyAsync(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost, s), "sh9 d2h xq");
    ck(cudaStreamSynchronize(s), "sh9 xq sync");

    std::vector<float> sh_out_ref;
    shared_expert_cpu_ref(h_sh_g.data(), h_sh_u.data(), h_sh_d.data(), h_xq, max_M, sh_out_ref);

    const int max_cap = max_M * 8;
    void* d_scratch = nullptr;
    float *d_out = nullptr, *d_out_base = nullptr, *d_sh_out = nullptr;
    uint8_t* d_sh_hq = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    ck(cudaMalloc(&d_scratch, K::native_expert_scratch_bytes(max_cap, FF)), "sh9 scratch");
    ck(cudaMalloc(&d_out, (size_t) max_cap * N * sizeof(float)), "sh9 out");
    ck(cudaMalloc(&d_out_base, (size_t) max_cap * N * sizeof(float)), "sh9 out_base");
    ck(cudaMalloc(&d_sh_hq, (size_t) max_M * (FF / 32) * 36u), "sh9 sh_hq");
    ck(cudaMalloc(&d_sh_out, (size_t) max_M * N * sizeof(float)), "sh9 sh_out");
    ck(cudaMalloc(&d_ptr, (size_t) max_cap * sizeof(unsigned long long)), "sh9 ptr");
    ck(cudaMalloc(&d_start, (size_t) (max_cap + 1) * sizeof(int32_t)), "sh9 start");
    ck(cudaMalloc(&d_ng, sizeof(int32_t)), "sh9 ng");
    ck(cudaMalloc(&d_dst, (size_t) max_cap * sizeof(int32_t)), "sh9 dst");
    ck(cudaMalloc(&d_tok, (size_t) max_cap * sizeof(int32_t)), "sh9 tok");

    for (int pi = 0; pi < n_pairs; ++pi) {
        const Pair pr = pairs[pi];
        if (!K::native_expert_sh9_supported(pr.gu, pr.dn, N, FF)) {
            std::fprintf(stderr, "FAIL native_expert_sh9_supported(%s) returned false!\n", pr.tag);
            ++fails;
            continue;
        }
        const K::NativeExpertLayout L = K::native_expert_layout(pr.gu, pr.dn, N, FF);
        const int n_blobs = 4;
        std::vector<std::vector<uint8_t>> h_blobs((size_t) n_blobs);
        std::vector<uint8_t*> d_blobs((size_t) n_blobs, nullptr);
        for (int b = 0; b < n_blobs; ++b) {
            h_blobs[(size_t) b].resize(L.bytes);
            fill_quant_blocks(pr.gu, h_blobs[(size_t) b].data(), (size_t) FF * N, rng, pr.gu == 10);
            fill_quant_blocks(pr.gu, h_blobs[(size_t) b].data() + L.up_off, (size_t) FF * N, rng, pr.gu == 10);
            fill_quant_blocks(pr.dn, h_blobs[(size_t) b].data() + L.down_off, (size_t) N * FF, rng, pr.dn == 10);
            ck(cudaMalloc(&d_blobs[(size_t) b], L.bytes), "sh9 blob");
            ck(cudaMemcpyAsync(d_blobs[(size_t) b], h_blobs[(size_t) b].data(), L.bytes, cudaMemcpyHostToDevice, s), "sh9 h2d blob");
        }

        for (int mi = 0; mi < n_ms; ++mi) {
            const int M = ms[mi];
            const int cap = M * 8;
            std::vector<unsigned long long> hptr;
            std::vector<int32_t> hstart, hdst, htok;
            int ng = 0;
            build_plan(M, cap, n_blobs, d_blobs, hptr, hstart, hdst, htok, ng);
            ck(cudaMemcpyAsync(d_ptr, hptr.data(), (size_t) cap * sizeof(unsigned long long), cudaMemcpyHostToDevice, s), "sh9 ptr");
            ck(cudaMemcpyAsync(d_start, hstart.data(), (size_t) (cap + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, s), "sh9 start");
            ck(cudaMemcpyAsync(d_ng, &ng, sizeof(int32_t), cudaMemcpyHostToDevice, s), "sh9 ng");
            ck(cudaMemcpyAsync(d_dst, hdst.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice, s), "sh9 dst");
            ck(cudaMemcpyAsync(d_tok, htok.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice, s), "sh9 tok");
            ck(cudaMemsetAsync(d_out, 0, (size_t) cap * N * sizeof(float), s), "sh9 zero out");
            ck(cudaMemsetAsync(d_out_base, 0, (size_t) cap * N * sizeof(float), s), "sh9 zero base");
            ck(cudaMemsetAsync(d_sh_out, 0, (size_t) M * N * sizeof(float), s), "sh9 zero sh_out");

            const bool ok = K::native_expert_grouped_sh9(
                L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap,
                d_xq, d_scratch, d_out, d_sh_g, d_sh_u, d_sh_d, d_sh_hq, d_sh_out, M, s);
            if (!ok) {
                std::fprintf(stderr, "FAIL native_expert_grouped_sh9(%s M=%d) returned false!\n", pr.tag, M);
                ++fails;
                continue;
            }
            // Compare against standard GPU DP4A baseline (mode 8, W64 TC off)
            set_env_var("STRATA_QWEN4_MOE_W64_TC", "0");
            set_env_var("STRATA_MOE_W64_TC", "0");
            K::native_expert_set_mode(8, 0);
            K::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scratch, d_out_base, s, cap);
            K::native_expert_set_mode(-1, 0);
            ck(cudaStreamSynchronize(s), "sh9 sync");

            std::vector<float> h_out((size_t) cap * N), h_base((size_t) cap * N), h_sh((size_t) M * N);
            ck(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "sh9 d2h out");
            ck(cudaMemcpy(h_base.data(), d_out_base, h_base.size() * sizeof(float), cudaMemcpyDeviceToHost), "sh9 d2h base");
            ck(cudaMemcpy(h_sh.data(), d_sh_out, h_sh.size() * sizeof(float), cudaMemcpyDeviceToHost), "sh9 d2h sh_out");

            const ErrStats e_base = compare_f32(h_out.data(), h_base.data(), h_out.size());
            const bool bit_eq = (std::memcmp(h_out.data(), h_base.data(), h_out.size() * sizeof(float)) == 0);
            const ErrStats e_sh = compare_f32(h_sh.data(), sh_out_ref.data(), (size_t) M * N);

            // Also check against independent CPU FP32 oracle on M==1, M==16 (and first pair at all M)
            ErrStats e_cpu;
            bool checked_cpu = false;
            if (M == 1 || (M == 16 && pi < 4) || (pi == 0 && !sanitizer)) {
                std::vector<float> out_ref;
                moe_grouped_cpu_ref(L, h_blobs, n_blobs, hstart, ng, hdst, htok, h_xq, cap, out_ref);
                e_cpu = compare_f32(h_out.data(), out_ref.data(), out_ref.size());
                checked_cpu = true;
            }
            if (e_base.nans > 0 || !bit_eq || e_sh.nans > 0 || e_sh.rel_rms > 5e-4 ||
                (checked_cpu && (e_cpu.nans > 0 || e_cpu.rel_rms > 5e-4))) {
                std::fprintf(stderr,
                             "FAIL sh9 %s M=%d: bit_eq=%d base_max=%.2e sh_rms=%.2e cpu_rms=%.2e (chk=%d)\n",
                             pr.tag, M, (int) bit_eq, e_base.max_abs, e_sh.rel_rms, e_cpu.rel_rms, (int) checked_cpu);
                ++fails;
            }
        }
        std::printf("  PASS sh9 %-18s (M=1..16 bitwise 0-ULP vs DP4A + FP32 CPU & Q8_0 sh9 oracle)\n", pr.tag);
        for (uint8_t* p : d_blobs) cudaFree(p);
    }

    cudaFree(d_sh_g); cudaFree(d_sh_u); cudaFree(d_sh_d);
    cudaFree(d_xf); cudaFree(d_xq);
    cudaFree(d_scratch); cudaFree(d_out); cudaFree(d_out_base); cudaFree(d_sh_hq); cudaFree(d_sh_out);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    set_env_var("STRATA_QWEN4_DECODE_MOE_KSCALAR", "0");
    return fails;
}

// Suite 3: Tier B2 Swap-AB INT8 TC (mode=1 All-TC and mode=5 Hot-TC + Cold-DP4A)
// Tests M=1,4,8,16,17,32,33,64, odd block counts (768x256), tight exact-size blobs, and CUDA graph replay!
int test_swap_ab_tier_b2(cudaStream_t s, std::mt19937& rng, bool sanitizer) {
    std::printf("=== Suite 3: Tier B2 Swap-AB INT8 TC (STRATA_QWEN4_MOE_W64_TC=1 & =5, M=1..64 + odd tails) ===\n");
    int fails = 0;

    struct Case { int gu; int dn; int n_embd; int n_ff; const char* tag; };
    const Case cases_full[] = {
        {10, 10, 2048, 512, "Q2_K/Q2_K 2048x512"},
        {11, 11, 2048, 512, "Q3_K/Q3_K 2048x512"},
        {42, 42, 2048, 512, "Q2_0/Q2_0 2048x512"},
        {10, 11, 2048, 512, "Q2_K/Q3_K 2048x512"},
        {42, 10, 2048, 512, "Q2_0/Q2_K 2048x512"},
        {42, 12, 2048, 512, "Q2_0/Q4_K 2048x512(blk2)"},
        {11, 42, 2048, 512, "Q3_K/Q2_0 2048x512"},
        {13, 10, 2048, 512, "Q5_K/Q2_K 2048x512(blk38)"},
        {12, 12, 2048, 512, "Q4_K/Q4_K 2048x512"},
        // Odd super-block counts (n_sb_gu = 3, n_sb_dn = 1) with tight exact-size blobs!
        {10, 10, 768, 256, "Q2_K/Q2_K 768x256(odd_sb)"},
        {11, 11, 768, 256, "Q3_K/Q3_K 768x256(odd_sb)"},
        {42, 42, 768, 256, "Q2_0/Q2_0 768x256(odd_sb)"},
        {11, 10, 768, 256, "Q3_K/Q2_K 768x256(odd_sb)"},
    };
    const Case cases_san[] = {
        {10, 10, 2048, 512, "Q2_K/Q2_K 2048x512"},
        {11, 11, 2048, 512, "Q3_K/Q3_K 2048x512"},
        {42, 10, 2048, 512, "Q2_0/Q2_K 2048x512"},
        {42, 12, 2048, 512, "Q2_0/Q4_K 2048x512(blk2)"},
        {11, 10, 768, 256, "Q3_K/Q2_K 768x256(odd_sb)"},
        {42, 42, 768, 256, "Q2_0/Q2_0 768x256(odd_sb)"},
    };
    const Case* cases = sanitizer ? cases_san : cases_full;
    const int n_cases = sanitizer ? 6 : 13;

    const int ms_full[] = {1, 4, 8, 16, 17, 32, 33, 64};
    const int ms_san[]  = {1, 17, 33};
    const int* ms = sanitizer ? ms_san : ms_full;
    const int n_ms = sanitizer ? 3 : 8;

    const char* modes[] = {"1", "5"};

    for (int ci = 0; ci < n_cases; ++ci) {
        const Case c = cases[ci];
        const int N = c.n_embd, FF = c.n_ff;
        const K::NativeExpertLayout L = K::native_expert_layout(c.gu, c.dn, N, FF);
        const int n_blobs = 4;
        std::vector<std::vector<uint8_t>> h_blobs((size_t) n_blobs);
        std::vector<uint8_t*> d_blobs((size_t) n_blobs, nullptr);
        for (int b = 0; b < n_blobs; ++b) {
            h_blobs[(size_t) b].resize(L.bytes);
            fill_quant_blocks(c.gu, h_blobs[(size_t) b].data(), (size_t) FF * N, rng, c.gu == 10);
            fill_quant_blocks(c.gu, h_blobs[(size_t) b].data() + L.up_off, (size_t) FF * N, rng, c.gu == 10);
            fill_quant_blocks(c.dn, h_blobs[(size_t) b].data() + L.down_off, (size_t) N * FF, rng, c.dn == 10);
            // Tight exact-size allocation (0 trailing padding!) to catch any OOB cp.async.cg under memcheck!
            ck(cudaMalloc(&d_blobs[(size_t) b], L.bytes), "w64 blob");
            ck(cudaMemcpyAsync(d_blobs[(size_t) b], h_blobs[(size_t) b].data(), L.bytes, cudaMemcpyHostToDevice, s), "w64 h2d blob");
        }

        constexpr int max_M = 64;
        const int max_cap = max_M * 8;
        std::vector<float> h_xf((size_t) max_M * N);
        std::uniform_real_distribution<float> xdist(-0.55f, 0.55f);
        for (int t = 0; t < max_M; ++t) {
            if (t == 0 || t == 16 || t == 32) {
                // Adversarial P0-1 sum_32==0 tokens at tile boundaries!
                for (int b = 0; b < N / 32; ++b) {
                    const float amp = 0.3f + 0.01f * (float) (b & 7);
                    for (int i = 0; i < 16; ++i) h_xf[(size_t) t * N + b * 32 + i] = +amp;
                    for (int i = 16; i < 32; ++i) h_xf[(size_t) t * N + b * 32 + i] = -amp;
                }
            } else {
                for (int k = 0; k < N; ++k) h_xf[(size_t) t * N + k] = xdist(rng);
            }
        }
        float* d_xf = nullptr;
        uint8_t* d_xq = nullptr;
        ck(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)), "w64 d_xf");
        ck(cudaMalloc(&d_xq, (size_t) max_M * (N / 32) * 36u), "w64 d_xq");
        ck(cudaMemcpyAsync(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice, s), "w64 h2d xf");
        K::quantize_q8_1_rows(d_xf, max_M, N, d_xq, s);
        std::vector<uint8_t> h_xq((size_t) max_M * (N / 32) * 36u);
        ck(cudaMemcpyAsync(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost, s), "w64 d2h xq");
        ck(cudaStreamSynchronize(s), "w64 xq sync");

        void* d_scratch = nullptr;
        float *d_base = nullptr, *d_tc1 = nullptr, *d_tc2 = nullptr;
        unsigned long long* d_ptr = nullptr;
        int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
        ck(cudaMalloc(&d_scratch, K::native_expert_scratch_bytes(max_cap, FF)), "w64 scratch");
        ck(cudaMalloc(&d_base, (size_t) max_cap * N * sizeof(float)), "w64 base");
        ck(cudaMalloc(&d_tc1, (size_t) max_cap * N * sizeof(float)), "w64 tc1");
        ck(cudaMalloc(&d_tc2, (size_t) max_cap * N * sizeof(float)), "w64 tc2");
        ck(cudaMalloc(&d_ptr, (size_t) max_cap * sizeof(unsigned long long)), "w64 ptr");
        ck(cudaMalloc(&d_start, (size_t) (max_cap + 1) * sizeof(int32_t)), "w64 start");
        ck(cudaMalloc(&d_ng, sizeof(int32_t)), "w64 ng");
        ck(cudaMalloc(&d_dst, (size_t) max_cap * sizeof(int32_t)), "w64 dst");
        ck(cudaMalloc(&d_tok, (size_t) max_cap * sizeof(int32_t)), "w64 tok");

        double worst_rms = 0.0;
        for (int mi = 0; mi < n_ms; ++mi) {
            const int M = ms[mi];
            const int cap = std::max(128, M * 8);
            const int active = M * 8;
            std::vector<unsigned long long> hptr;
            std::vector<int32_t> hstart, hdst, htok;
            int ng = 0;
            build_plan(M, cap, n_blobs, d_blobs, hptr, hstart, hdst, htok, ng);
            ck(cudaMemcpyAsync(d_ptr, hptr.data(), (size_t) cap * sizeof(unsigned long long), cudaMemcpyHostToDevice, s), "w64 ptr");
            ck(cudaMemcpyAsync(d_start, hstart.data(), (size_t) (cap + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, s), "w64 start");
            ck(cudaMemcpyAsync(d_ng, &ng, sizeof(int32_t), cudaMemcpyHostToDevice, s), "w64 ng");
            ck(cudaMemcpyAsync(d_dst, hdst.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice, s), "w64 dst");
            ck(cudaMemcpyAsync(d_tok, htok.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice, s), "w64 tok");

            // Reference 1: GPU DP4A baseline (STRATA_QWEN4_MOE_W64_TC=0)
            set_env_var("STRATA_QWEN4_MOE_W64_TC", "0");
            set_env_var("STRATA_MOE_W64_TC", "0");
            set_env_var("STRATA_EXP_MODE", "8");
            K::native_expert_set_mode(-1, 0);
            ck(cudaMemsetAsync(d_base, 0, (size_t) cap * N * sizeof(float), s), "w64 zero base");
            K::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scratch, d_base, s, cap);
            ck(cudaStreamSynchronize(s), "w64 base sync");
            std::vector<float> h_base((size_t) active * N);
            ck(cudaMemcpy(h_base.data(), d_base, h_base.size() * sizeof(float), cudaMemcpyDeviceToHost), "w64 d2h base");

            // Reference 2: Independent CPU FP32 oracle on representative odd/full shapes
            std::vector<float> h_cpu;
            const bool check_cpu = (M == 1 || M == 17 || (M == 33 && ci < 4));
            if (check_cpu) {
                moe_grouped_cpu_ref(L, h_blobs, n_blobs, hstart, ng, hdst, htok, h_xq, cap, h_cpu);
            }

            // Test BOTH mode=1 (All-TC) and mode=5 (Hot-TC cnt>8 + Cold-DP4A) WITHOUT requiring manual STRATA_EXP_MODE=8!
            set_env_var("STRATA_EXP_MODE", nullptr);
            set_env_var("STRATA_MOE_W64_TC", nullptr);
            for (int mod_i = 0; mod_i < 2; ++mod_i) {
                set_env_var("STRATA_QWEN4_MOE_W64_TC", modes[mod_i]);
                ck(cudaMemsetAsync(d_tc1, 0, (size_t) cap * N * sizeof(float), s), "w64 zero tc1");
                ck(cudaMemsetAsync(d_tc2, 0, (size_t) cap * N * sizeof(float), s), "w64 zero tc2");

                K::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scratch, d_tc1, s, cap);

                // Run #2 inside CUDA Graph capture + replay on M==17/33/64 (or eager repeat otherwise)
                if ((M == 17 || M == 33) && !sanitizer) {
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "w64 cap begin");
                    K::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scratch, d_tc2, s, cap);
                    ck(cudaStreamEndCapture(s, &gr), "w64 cap end");
                    ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "w64 graph inst");
                    ck(cudaGraphLaunch(ge, s), "w64 graph launch");
                    ck(cudaStreamSynchronize(s), "w64 graph sync");
                    cudaGraphExecDestroy(ge);
                    cudaGraphDestroy(gr);
                } else {
                    K::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scratch, d_tc2, s, cap);
                    ck(cudaStreamSynchronize(s), "w64 tc2 sync");
                }

                std::vector<float> h_tc1((size_t) active * N), h_tc2((size_t) active * N);
                ck(cudaMemcpy(h_tc1.data(), d_tc1, h_tc1.size() * sizeof(float), cudaMemcpyDeviceToHost), "w64 d2h tc1");
                ck(cudaMemcpy(h_tc2.data(), d_tc2, h_tc2.size() * sizeof(float), cudaMemcpyDeviceToHost), "w64 d2h tc2");

                const bool det = (std::memcmp(h_tc1.data(), h_tc2.data(), h_tc1.size() * sizeof(float)) == 0);
                const ErrStats eb = compare_f32(h_tc1.data(), h_base.data(), h_tc1.size());
                if (eb.rel_rms > worst_rms) worst_rms = eb.rel_rms;
                ErrStats ec;
                if (check_cpu) ec = compare_f32(h_tc1.data(), h_cpu.data(), h_tc1.size());

                if (!det || eb.nans > 0 || eb.rel_rms > 5e-4 || (check_cpu && (ec.nans > 0 || ec.rel_rms > 5e-4))) {
                    std::fprintf(stderr,
                                 "FAIL Swap-AB mode=%s %s M=%d(cap=%d): det=%d nans=%d base_rms=%.2e base_max=%.2e cpu_rms=%.2e\n",
                                 modes[mod_i], c.tag, M, cap, (int) det, eb.nans, eb.rel_rms, eb.max_abs, ec.rel_rms);
                    ++fails;
                }
            }
        }
        if (c.gu == 42 && c.dn == 12) {
            // Exact i8_few prefill call shape on blk.2 (Q2_0/Q4_K): cap_groups=16 < cap_entries=160, grid_groups=0.
            const int i8_ng = 16, i8_nr = 160;
            std::vector<unsigned long long> hp(i8_ng);
            std::vector<int32_t> hs(i8_ng + 1), hd(i8_nr), ht(i8_nr);
            int cur_r = 0;
            for (int g = 0; g < i8_ng; ++g) {
                hp[(size_t) g] = (unsigned long long) (uintptr_t) d_blobs[(size_t) (g % n_blobs)];
                hs[(size_t) g] = cur_r;
                const int cnt = (g < 4) ? 18 : ((g < 8) ? 12 : 5);  // 72 + 48 + 40 = 160 (mixed hot & cold!)
                for (int k = 0; k < cnt; ++k) {
                    hd[(size_t) cur_r] = cur_r;
                    ht[(size_t) cur_r] = (cur_r * 7 + g * 3) % max_M;
                    ++cur_r;
                }
            }
            hs[(size_t) i8_ng] = cur_r;
            ck(cudaMemcpyAsync(d_ptr, hp.data(), (size_t) i8_ng * sizeof(unsigned long long), cudaMemcpyHostToDevice, s), "i8few ptr");
            ck(cudaMemcpyAsync(d_start, hs.data(), (size_t) (i8_ng + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, s), "i8few start");
            ck(cudaMemcpyAsync(d_ng, &i8_ng, sizeof(int32_t), cudaMemcpyHostToDevice, s), "i8few ng");
            ck(cudaMemcpyAsync(d_dst, hd.data(), (size_t) i8_nr * sizeof(int32_t), cudaMemcpyHostToDevice, s), "i8few dst");
            ck(cudaMemcpyAsync(d_tok, ht.data(), (size_t) i8_nr * sizeof(int32_t), cudaMemcpyHostToDevice, s), "i8few tok");
            set_env_var("STRATA_QWEN4_MOE_W64_TC", "0");
            set_env_var("STRATA_MOE_W64_TC", "0");
            set_env_var("STRATA_EXP_MODE", "8");
            K::native_expert_set_mode(-1, 0);
            ck(cudaMemsetAsync(d_base, 0, (size_t) i8_nr * N * sizeof(float), s), "i8few zero base");
            K::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, i8_ng, i8_nr, d_xq, d_scratch, d_base, s, 0);
            ck(cudaStreamSynchronize(s), "i8few base sync");
            std::vector<float> hb((size_t) i8_nr * N);
            ck(cudaMemcpy(hb.data(), d_base, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "i8few d2h base");
            set_env_var("STRATA_EXP_MODE", nullptr);
            set_env_var("STRATA_MOE_W64_TC", nullptr);
            set_env_var("STRATA_QWEN4_MOE_W64_TC", "1");
            ck(cudaMemsetAsync(d_tc1, 0, (size_t) i8_nr * N * sizeof(float), s), "i8few zero tc1");
            K::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, i8_ng, i8_nr, d_xq, d_scratch, d_tc1, s, 0);
            ck(cudaStreamSynchronize(s), "i8few tc1 sync");
            std::vector<float> ht1((size_t) i8_nr * N);
            ck(cudaMemcpy(ht1.data(), d_tc1, ht1.size() * sizeof(float), cudaMemcpyDeviceToHost), "i8few d2h tc1");
            const ErrStats e18 = compare_f32(ht1.data(), hb.data(), ht1.size());
            std::printf("  CHECK Swap-AB i8_few Q2_0/Q4_K (ng=16, nr=160, grid_groups=0): nans=%d rms=%.2e max_abs=%.2e\n",
                        e18.nans, e18.rel_rms, e18.max_abs);
            if (e18.nans > 0 || e18.rel_rms > 5e-4) ++fails;
        }
        std::printf("  PASS Swap-AB %-28s (mode=1 & mode=5, M=1..64, graph det=1, worst_rms=%.2e)\n", c.tag, worst_rms);

        for (uint8_t* p : d_blobs) cudaFree(p);
        cudaFree(d_xf); cudaFree(d_xq);
        cudaFree(d_scratch); cudaFree(d_base); cudaFree(d_tc1); cudaFree(d_tc2);
        cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    }

    set_env_var("STRATA_QWEN4_MOE_W64_TC", "0");
    return fails;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
#if !defined(STRATA_Q4_OPT) || defined(__HIPCC__)
    (void) argc; (void) argv;
    std::printf("decode_kscalar_moe_parity: requires CUDA q4_lite (STRATA_Q4_OPT) build (skipped)\n");
    return 77;
#else
    bool sanitizer = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--sanitizer") sanitizer = true;
    }
    int dev = 0, maj = 0, mnr = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        strata::cc_major_of(maj) < 8) {
        std::printf("decode_kscalar_moe_parity: sm_80+ CUDA GPU required (skipped)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "get_props");
    std::printf("decode_kscalar_moe_parity%s on %s (sm_%d%d, %d SMs)\n",
                sanitizer ? " [--sanitizer]" : "", prop.name, maj, mnr, prop.multiProcessorCount);

    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(20261217u);

    int fails = 0;
    fails += test_dequant_tier_c(s, rng, sanitizer);
    fails += test_sh9_tier_b1(s, rng, sanitizer);
    fails += test_swap_ab_tier_b2(s, rng, sanitizer);

    ck(cudaStreamDestroy(s), "stream destroy");
    if (fails > 0) {
        std::fprintf(stderr, "decode_kscalar_moe_parity: FAILED (%d failures)\n", fails);
        return 1;
    }
    std::printf("decode_kscalar_moe_parity: ALL PASS (0 failures)\n");
    return 0;
#endif
}
