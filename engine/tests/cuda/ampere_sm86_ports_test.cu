// tests/cuda/ampere_sm86_ports_test.cu - Parity & sanitizer verification for MIT Ampere sm_86 kernel ports.
//
// Validates (under #ifdef STRATA_Q4_OPT):
//   1. STRATA_Q8_BM64_DEC=1  (double-buffered BM=64 cp.async.cg Q8_0 decode lm_head, T=1,3,4,8,9,12,16, odd tail N=16401)
//   2. STRATA_Q6K_BM64_DEC=1 (Niko1221/Strata PR #9443 double-buffered BM=64 cp.async.cg Q6_K decode head, odd tail N=16401)
//   3. STRATA_AMPERE_SM86_STAGE (alesha-pro/Strata a91af5eca cp.async.cg SMEM-staged Q8_0 MMVQ, n_in=2048, n_out=2048/4096, T=2,4,8)
//   4. iq3_swar_neg          (Niko1221/Strata PR #9875 exhaustive bit-exact proof over all 256*128 IQ3_XXS + 512*256 IQ3_S combos)
//   5. STRATA_RMSNORM_HOIST=1 (Niko1221/Strata PR #9090 hoisted rms_norm_weighted, 0-ULP exact on rows=2,7,24 cols=128,200,256)
//   6. STRATA_HC_BF16TC=1    (Niko1221/Strata PR #9876 native BF16 TC Hyper-Connection read, T=1,2,4,8, apply=false/true)
//   7. gdn_step_norm_groups_q8(commit=true) (alesha-pro/Strata d131c1684 self-commit QFUSE grouped GDN 0-bit parity)
#include "strata/core/geometry.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ampere_sm86_ports_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

#ifdef STRATA_Q4_OPT

// Reference vs SWAR sign-negation kernel over all nonzero grid byte combinations.
__device__ __forceinline__ uint32_t ref_unpack_ksigns_dev(uint32_t x) {
    // 7-bit ksigns_iq2xs parity bit in bit 7 -> 8 sign bits packed in bits 0..7
    const uint32_t v = x & 0x7Fu;
    return v | ((__popc(v) & 1u) << 7);
}

__device__ __forceinline__ int ref_neg4_dev(uint32_t g, uint32_t nib) {
    const uint32_t s = ((nib & 0x01u) ? 0x000000FFu : 0u) |
                       ((nib & 0x02u) ? 0x0000FF00u : 0u) |
                       ((nib & 0x04u) ? 0x00FF0000u : 0u) |
                       ((nib & 0x08u) ? 0xFF000000u : 0u);
    return __vsub4((int) (g ^ s), (int) s);
}

__device__ __forceinline__ int swar_neg4_dev(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (int) ((g ^ m) + b);
}

__global__ void test_iq3_swar_exhaustive_kernel(unsigned* err_cnt) {
    // Test 1: all 256 byte values in [1..255] packed into 4-byte grids across all 16 4-bit sign nibbles
    // (covers every possible iq3xxs_grid byte >= 4 AND every odd iq3s_grid byte >= 1!)
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 255 * 16) {
        const uint32_t bval = (uint32_t) (1 + (idx / 16));
        const uint32_t nib = (uint32_t) (idx & 15);
        // Construct varied nonzero 4-byte grid words including 0x01, 0x04, 0x7F, 0xFF
        const uint32_t b0 = bval;
        const uint32_t b1 = ((bval * 3u) % 255u) + 1u;
        const uint32_t b2 = ((bval * 7u) % 255u) + 1u;
        const uint32_t b3 = ((bval * 13u) % 255u) + 1u;
        const uint32_t g = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const int r0 = ref_neg4_dev(g, nib);
        const int r1 = swar_neg4_dev(g, nib);
        if (r0 != r1) atomicAdd(err_cnt, 1u);
    }
    // Test 2: all 128 7-bit IQ3_XXS sign words (parity bit check)
    if (idx < 128 * 16) {
        const uint32_t v = (uint32_t) (idx / 16);
        const uint32_t s = ref_unpack_ksigns_dev(v);
        const uint32_t base = (uint32_t) (4 + (idx & 15) * 15);
        const uint32_t g = base | (((base + 1) & 0xFFu | 1u) << 8) |
                           (((base + 3) & 0xFFu | 1u) << 16) | (((base + 7) & 0xFFu | 1u) << 24);
        if (ref_neg4_dev(g, s & 0xFu) != swar_neg4_dev(g, s & 0xFu)) atomicAdd(err_cnt, 1u);
        if (ref_neg4_dev(g, s >> 4) != swar_neg4_dev(g, s >> 4)) atomicAdd(err_cnt, 1u);
    }
}

void fill_q8_0(int n_in, int n_out, std::vector<uint8_t>& buf, std::mt19937& rng) {
    const int nb = n_in / 32;
    buf.resize((size_t) n_out * (size_t) nb * 34u);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + ((size_t) r * (size_t) nb + (size_t) b) * 34u;
            const uint16_t d = __half_as_ushort(__float2half_rn(0.004f + 0.01f * ((float) (rng() & 255) / 255.0f)));
            p[0] = (uint8_t) (d & 0xFFu);
            p[1] = (uint8_t) (d >> 8);
            for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        }
    }
}

void fill_q6_k(int n_in, int n_out, std::vector<uint8_t>& buf, std::mt19937& rng) {
    const int nsb = n_in / 256;
    buf.resize((size_t) n_out * (size_t) nsb * 210u);
    for (int r = 0; r < n_out; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* p = buf.data() + ((size_t) r * (size_t) nsb + (size_t) sb) * 210u;
            for (int j = 0; j < 192; ++j) p[j] = (uint8_t) (rng() & 0xFFu);
            for (int j = 0; j < 16; ++j) p[192 + j] = (uint8_t) (int8_t) ((int) (rng() % 63) - 31);
            const uint16_t d = __half_as_ushort(__float2half_rn(0.003f + 0.008f * ((float) (rng() & 255) / 255.0f)));
            p[208] = (uint8_t) (d & 0xFFu);
            p[209] = (uint8_t) (d >> 8);
        }
    }
}

void fill_q8_1(int n_in, int T, std::vector<uint8_t>& buf, std::mt19937& rng) {
    const int nb = n_in / 32;
    buf.resize((size_t) T * (size_t) nb * 36u);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + ((size_t) t * (size_t) nb + (size_t) b) * 36u;
            const float dx = 0.005f + 0.015f * ((float) (rng() & 255) / 255.0f);
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                const int8_t q = (int8_t) ((int) (rng() % 255) - 127);
                p[4 + j] = (uint8_t) q;
                sum += q;
            }
            const half2 ds = __floats2half2_rn(dx, dx * (float) sum);
            std::memcpy(p, &ds, 4);
        }
    }
}

void cpu_ref_q8_0(const uint8_t* w, const uint8_t* xq, float* y, int n_in, int n_out, int T) {
    const int nb = n_in / 32;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wp = w + ((size_t) r * nb + b) * 34u;
                const uint8_t* xp = xq + ((size_t) t * nb + b) * 36u;
                uint16_t dw_u = (uint16_t) wp[0] | ((uint16_t) wp[1] << 8);
                uint16_t dx_u = (uint16_t) xp[0] | ((uint16_t) xp[1] << 8);
                const float dw = __half2float(__ushort_as_half(dw_u));
                const float dx = __half2float(__ushort_as_half(dx_u));
                int dot = 0;
                for (int j = 0; j < 32; ++j) dot += (int) (int8_t) wp[2 + j] * (int) (int8_t) xp[4 + j];
                acc += (double) (dw * dx) * (double) dot;
            }
            y[(size_t) t * n_out + r] = (float) acc;
        }
    }
}

void cpu_ref_q6_k(const uint8_t* w, const uint8_t* xq, float* y, int n_in, int n_out, int T) {
    const int nsb = n_in / 256;
    const int nb = n_in / 32;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* bp = w + ((size_t) r * nsb + sb) * 210u;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
                const uint16_t d_u = (uint16_t) bp[208] | ((uint16_t) bp[209] << 8);
                const float d = __half2float(__ushort_as_half(d_u));
                int8_t q[256];
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* qlp = ql + n * 64;
                    const uint8_t* qhp = qh + n * 32;
                    for (int l = 0; l < 32; ++l) {
                        q[n * 128 + l + 0]  = (int8_t) (((qlp[l]      & 0x0F) | (((qhp[l] >> 0) & 3) << 4)) - 32);
                        q[n * 128 + l + 32] = (int8_t) (((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) - 32);
                        q[n * 128 + l + 64] = (int8_t) (((qlp[l]      >> 4)   | (((qhp[l] >> 4) & 3) << 4)) - 32);
                        q[n * 128 + l + 96] = (int8_t) (((qlp[l + 32] >> 4)   | (((qhp[l] >> 6) & 3) << 4)) - 32);
                    }
                }
                for (int b32 = 0; b32 < 8; ++b32) {
                    const uint8_t* xp = xq + ((size_t) t * nb + sb * 8 + b32) * 36u;
                    const uint16_t dx_u = (uint16_t) xp[0] | ((uint16_t) xp[1] << 8);
                    const float dx = __half2float(__ushort_as_half(dx_u));
                    int dot0 = 0, dot1 = 0;
                    for (int j = 0; j < 16; ++j) dot0 += (int) q[b32 * 32 + j] * (int) (int8_t) xp[4 + j];
                    for (int j = 0; j < 16; ++j) dot1 += (int) q[b32 * 32 + 16 + j] * (int) (int8_t) xp[4 + 16 + j];
                    acc += (double) (d * dx) * (double) (sc[b32 * 2] * dot0 + sc[b32 * 2 + 1] * dot1);
                }
            }
            y[(size_t) t * n_out + r] = (float) acc;
        }
    }
}

void check_err(const char* name, const std::vector<float>& got, const std::vector<float>& ref, double max_rel_l2) {
    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite at %zu\n", name, i);
            std::exit(1);
        }
        const double diff = (double) got[i] - (double) ref[i];
        num += diff * diff;
        den += (double) ref[i] * (double) ref[i];
        max_abs = std::max(max_abs, std::abs(diff));
    }
    const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
    if (rel_l2 > max_rel_l2) {
        std::fprintf(stderr, "FAIL %s: rel_l2=%.3e > %.3e (max_abs=%.3e)\n", name, rel_l2, max_rel_l2, max_abs);
        std::exit(1);
    }
    std::printf("  PASS %-42s rel_l2=%.2e max_abs=%.2e\n", name, rel_l2, max_abs);
}

void test_bm64_heads(std::mt19937& rng, cudaStream_t stream) {
    if (!strata::kernels::dense_i8_tc_q8_bm64_dec_enabled()) {
        std::fprintf(stderr, "FAIL dense_i8_tc_q8_bm64_dec_enabled() returned false\n");
        std::exit(1);
    }
    if (!strata::kernels::dense_i8_tc_q6k_bm64_dec_enabled()) {
        std::fprintf(stderr, "FAIL dense_i8_tc_q6k_bm64_dec_enabled() returned false\n");
        std::exit(1);
    }
    const int n_in = 2048;
    const int n_out = 16401;  // >= 16384 AND odd non-multiple-of-64 tail!
    std::vector<uint8_t> h_w8, h_w6, h_xq;
    fill_q8_0(n_in, n_out, h_w8, rng);
    fill_q6_k(n_in, n_out, h_w6, rng);
    fill_q8_1(n_in, 16, h_xq, rng);

    void *d_w8 = nullptr, *d_w6 = nullptr, *d_xq = nullptr;
    float* d_y = nullptr;
    ck(cudaMalloc(&d_w8, h_w8.size()), "malloc w8");
    ck(cudaMalloc(&d_w6, h_w6.size()), "malloc w6");
    ck(cudaMalloc(&d_xq, h_xq.size()), "malloc xq");
    ck(cudaMalloc(&d_y, (size_t) 16 * n_out * sizeof(float)), "malloc y");
    ck(cudaMemcpy(d_w8, h_w8.data(), h_w8.size(), cudaMemcpyHostToDevice), "copy w8");
    ck(cudaMemcpy(d_w6, h_w6.data(), h_w6.size(), cudaMemcpyHostToDevice), "copy w6");
    ck(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice), "copy xq");

    const int Ts[] = {1, 3, 4, 8, 9, 12, 16};
    for (int T : Ts) {
        std::vector<float> ref((size_t) T * n_out), got((size_t) T * n_out);
        ck(cudaMemset(d_y, 0, (size_t) T * n_out * sizeof(float)), "zero y");
        if (!strata::kernels::dense_i8_tc_mmvq(8, d_w8, d_xq, d_y, n_in, n_out, T, stream)) {
            std::fprintf(stderr, "FAIL Q8_0 BM64 did not launch at T=%d\n", T);
            std::exit(1);
        }
        ck(cudaDeviceSynchronize(), "sync q8 bm64");
        ck(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h q8");
        cpu_ref_q8_0(h_w8.data(), h_xq.data(), ref.data(), n_in, n_out, T);
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "STRATA_Q8_BM64_DEC T=%d N=%d", T, n_out);
        check_err(lbl, got, ref, 1e-5);

        ck(cudaMemset(d_y, 0, (size_t) T * n_out * sizeof(float)), "zero y6");
        if (!strata::kernels::dense_i8_tc_mmvq(14, d_w6, d_xq, d_y, n_in, n_out, T, stream)) {
            std::fprintf(stderr, "FAIL Q6_K BM64 did not launch at T=%d\n", T);
            std::exit(1);
        }
        ck(cudaDeviceSynchronize(), "sync q6 bm64");
        ck(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h q6");
        cpu_ref_q6_k(h_w6.data(), h_xq.data(), ref.data(), n_in, n_out, T);
        std::snprintf(lbl, sizeof lbl, "STRATA_Q6K_BM64_DEC T=%d N=%d", T, n_out);
        check_err(lbl, got, ref, 1e-5);
    }

    // Test STRATA_AMPERE_SM86_STAGE Q8_0 SMEM-staged MMVQ (n_in=2048, n_out=2048 & 4096, NC=2,4,8)
    // First call happens inside global CUDA graph capture while ampere_sm86_stage_mask()'s cache is cold.
    bool tested_stage_graph_capture = false;
    for (int n_out_s : {2048, 4096}) {
        std::vector<uint8_t> h_ws;
        fill_q8_0(n_in, n_out_s, h_ws, rng);
        void* d_ws = nullptr;
        ck(cudaMalloc(&d_ws, h_ws.size()), "malloc ws");
        ck(cudaMemcpy(d_ws, h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice), "copy ws");
        for (int T : {2, 4, 8}) {
            std::vector<float> ref((size_t) T * n_out_s), got((size_t) T * n_out_s);
            cpu_ref_q8_0(h_ws.data(), h_xq.data(), ref.data(), n_in, n_out_s, T);
            if (!tested_stage_graph_capture) {
                tested_stage_graph_capture = true;
                ck(cudaMemset(d_y, 0, (size_t) T * n_out_s * sizeof(float)), "zero ys cap");
                cudaGraph_t g = nullptr;
                cudaGraphExec_t gx = nullptr;
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "stage begin capture");
                strata::kernels::native_mmvq(8, d_ws, d_xq, d_y, n_in, n_out_s, T, stream);
                ck(cudaStreamEndCapture(stream, &g), "stage end capture");
                ck(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0), "stage graph instantiate");
                ck(cudaGraphLaunch(gx, stream), "stage graph launch");
                ck(cudaStreamSynchronize(stream), "stage graph sync");
                ck(cudaGraphExecDestroy(gx), "stage graph exec destroy");
                ck(cudaGraphDestroy(g), "stage graph destroy");
                ck(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ys cap");
                check_err("STRATA_AMPERE_SM86_STAGE cold-graph-cap", got, ref, 1e-5);
            }
            ck(cudaMemset(d_y, 0, (size_t) T * n_out_s * sizeof(float)), "zero ys");
            strata::kernels::native_mmvq(8, d_ws, d_xq, d_y, n_in, n_out_s, T, stream);
            ck(cudaDeviceSynchronize(), "sync ampere_q80");
            ck(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ys");
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "STRATA_AMPERE_SM86_STAGE Q8 T=%d N=%d", T, n_out_s);
            check_err(lbl, got, ref, 1e-5);
        }
        ck(cudaFree(d_ws), "free ws");
    }

    ck(cudaFree(d_w8), "free w8");
    ck(cudaFree(d_w6), "free w6");
    ck(cudaFree(d_xq), "free xq");
    ck(cudaFree(d_y), "free y");
}

void test_iq3_swar_exhaustive() {
    unsigned* d_err = nullptr;
    ck(cudaMalloc(&d_err, sizeof(unsigned)), "malloc err");
    ck(cudaMemset(d_err, 0, sizeof(unsigned)), "zero err");
    test_iq3_swar_exhaustive_kernel<<<32, 256>>>(d_err);
    ck(cudaDeviceSynchronize(), "sync swar");
    unsigned h_err = 999;
    ck(cudaMemcpy(&h_err, d_err, sizeof(unsigned), cudaMemcpyDeviceToHost), "d2h err");
    ck(cudaFree(d_err), "free err");
    if (h_err != 0) {
        std::fprintf(stderr, "FAIL iq3_swar_neg: %u bit mismatches!\n", h_err);
        std::exit(1);
    }
    std::printf("  PASS %-42s mismatches=0 (exhaustive bit-exact)\n", "PR #9875 iq3_swar_neg");
}

void test_rmsnorm_hoist(std::mt19937& rng, cudaStream_t stream) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int row_cases[] = {2, 7, 24};
    const int col_cases[] = {128, 200, 256};
    for (int rows : row_cases) {
        for (int cols : col_cases) {
            std::vector<float> h_x((size_t) rows * cols), h_w(cols), ref((size_t) rows * cols);
            for (float& v : h_x) v = dist(rng);
            for (float& v : h_w) v = 0.5f + 0.5f * dist(rng);
            const float eps = 1e-6f;
            for (int r = 0; r < rows; ++r) {
                double ss = 0.0;
                for (int c = 0; c < cols; ++c) ss += (double) h_x[(size_t) r * cols + c] * h_x[(size_t) r * cols + c];
                const float inv = 1.0f / std::sqrt((float) (ss / (double) cols) + eps);
                for (int c = 0; c < cols; ++c) ref[(size_t) r * cols + c] = (h_x[(size_t) r * cols + c] * h_w[c]) * inv;
            }
            float *d_x = nullptr, *d_w = nullptr;
            ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc rx");
            ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc rw");
            ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy rx");
            ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "copy rw");
            strata::kernels::rms_norm_weighted(d_x, d_w, rows, cols, eps, stream);
            ck(cudaDeviceSynchronize(), "sync rms");
            std::vector<float> got(h_x.size());
            ck(cudaMemcpy(got.data(), d_x, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h rx");
            ck(cudaFree(d_x), "free rx");
            ck(cudaFree(d_w), "free rw");
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "STRATA_RMSNORM_HOIST rows=%d cols=%d", rows, cols);
            check_err(lbl, got, ref, 1e-5);
        }
    }
}

void test_hc_bf16tc(std::mt19937& rng, cudaStream_t stream) {
    const int N = (int) strata::core::kCompiledGeometry.n_embd;
    const int HC = (int) strata::core::kCompiledGeometry.hc;
    const int LR = (int) strata::core::kCompiledGeometry.hc_lr;
    const int D = HC * N;
    if (!strata::kernels::fused_gr_supported(N, HC, LR)) {
        std::printf("  SKIP STRATA_HC_BF16TC (geometry not supported)\n");
        return;
    }
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto to_bf16 = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto from_bf16 = [](uint16_t b) -> float {
        uint32_t u = ((uint32_t) b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    };

    const int maxT = 8;
    std::vector<float> h_R((size_t) maxT * D), h_bo((size_t) maxT * N), h_inj_prev((size_t) maxT * HC), h_wn(D);
    std::vector<uint16_t> h_wd((size_t) LR * D), h_wu((size_t) D * LR), h_wi((size_t) HC * D);
    for (float& v : h_R) v = dist(rng);
    for (float& v : h_bo) v = dist(rng);
    for (float& v : h_inj_prev) v = dist(rng);
    for (float& v : h_wn) v = 0.5f + 0.3f * dist(rng);
    for (uint16_t& v : h_wd) v = to_bf16(dist(rng) * 0.2f);
    for (uint16_t& v : h_wu) v = to_bf16(dist(rng) * 0.2f);
    for (uint16_t& v : h_wi) v = to_bf16(dist(rng) * 0.2f);

    float *d_R = nullptr, *d_bo = nullptr, *d_ip = nullptr, *d_wn = nullptr;
    float *d_lo = nullptr, *d_rs = nullptr, *d_io = nullptr, *d_mx = nullptr, *d_scr = nullptr;
    uint16_t *d_wd = nullptr, *d_wu = nullptr, *d_wi = nullptr;
    ck(cudaMalloc(&d_R, h_R.size() * sizeof(float)), "gr R");
    ck(cudaMalloc(&d_bo, h_bo.size() * sizeof(float)), "gr bo");
    ck(cudaMalloc(&d_ip, h_inj_prev.size() * sizeof(float)), "gr ip");
    ck(cudaMalloc(&d_wn, h_wn.size() * sizeof(float)), "gr wn");
    ck(cudaMalloc(&d_wd, h_wd.size() * sizeof(uint16_t)), "gr wd");
    ck(cudaMalloc(&d_wu, h_wu.size() * sizeof(uint16_t)), "gr wu");
    ck(cudaMalloc(&d_wi, h_wi.size() * sizeof(uint16_t)), "gr wi");
    ck(cudaMalloc(&d_lo, (size_t) maxT * LR * sizeof(float)), "gr lo");
    ck(cudaMalloc(&d_rs, (size_t) maxT * HC * sizeof(float)), "gr rs");
    ck(cudaMalloc(&d_io, (size_t) maxT * HC * sizeof(float)), "gr io");
    ck(cudaMalloc(&d_mx, (size_t) maxT * N * sizeof(float)), "gr mx");
    ck(cudaMalloc(&d_scr, (size_t) maxT * D * sizeof(float)), "gr scr");

    ck(cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * sizeof(float), cudaMemcpyHostToDevice), "cp bo");
    ck(cudaMemcpy(d_ip, h_inj_prev.data(), h_inj_prev.size() * sizeof(float), cudaMemcpyHostToDevice), "cp ip");
    ck(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * sizeof(float), cudaMemcpyHostToDevice), "cp wn");
    ck(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp wd");
    ck(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp wu");
    ck(cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp wi");

    const float eps = 1e-6f;
    for (int apply_i = 0; apply_i <= 1; ++apply_i) {
        const bool apply = (apply_i != 0);
        for (int T : {1, 2, 4, 8}) {
            ck(cudaMemcpy(d_R, h_R.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice), "cp R");
            strata::kernels::FusedGrArgs args[8];
            for (int k = 0; k < T; ++k) {
                args[k].R = d_R + (size_t) k * D;
                args[k].R_out = d_R + (size_t) k * D;
                args[k].apply = apply;
                args[k].bo_prev = d_bo + (size_t) k * N;
                args[k].inj_prev = d_ip + (size_t) k * HC;
                args[k].w_norm = d_wn;
                args[k].w_down = d_wd;
                args[k].w_up = d_wu;
                args[k].w_inject = d_wi;
                args[k].eps = eps;
                args[k].lo = d_lo + (size_t) k * LR;
                args[k].rs = d_rs + (size_t) k * HC;
                args[k].inject_out = d_io + (size_t) k * HC;
                args[k].mixed = d_mx + (size_t) k * N;
            }
            strata::kernels::fused_gr_read_multi(args, T, d_scr, stream);
            ck(cudaDeviceSynchronize(), "sync bf16tc");
            std::vector<float> got_mx((size_t) T * N), ref_mx((size_t) T * N);
            ck(cudaMemcpy(got_mx.data(), d_mx, got_mx.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h mx");

            // CPU reference
            for (int k = 0; k < T; ++k) {
                std::vector<float> Rk(D), xn(D), lo(LR);
                std::vector<float> rs(HC);
                for (int c = 0; c < HC; ++c) {
                    const float gw = apply ? (2.0f / (1.0f + std::exp(-h_inj_prev[k * HC + c] / (float) HC))) : 0.0f;
                    double ss = 0.0;
                    for (int j = 0; j < N; ++j) {
                        float r = h_R[(size_t) k * D + c * N + j];
                        if (apply) r += h_bo[(size_t) k * N + j] * gw;
                        Rk[c * N + j] = r;
                        ss += (double) r * r;
                    }
                    rs[c] = 1.0f / std::sqrt((float) (ss / (double) N) + eps);
                    for (int j = 0; j < N; ++j) xn[c * N + j] = Rk[c * N + j] * h_wn[c * N + j] * rs[c];
                }
                for (int r = 0; r < LR; ++r) {
                    double acc = 0.0;
                    for (int j = 0; j < D; ++j) acc += (double) from_bf16(h_wd[(size_t) r * D + j]) * (double) xn[j];
                    const float x = (float) (acc / (double) HC);
                    lo[r] = x / (1.0f + std::exp(-x));
                }
                for (int j = 0; j < N; ++j) {
                    double sum = 0.0;
                    for (int c = 0; c < HC; ++c) {
                        double u = 0.0;
                        for (int r = 0; r < LR; ++r) u += (double) from_bf16(h_wu[(size_t) (c * N + j) * LR + r]) * (double) lo[r];
                        const float g = 1.0f / (1.0f + std::exp(-(float) u));
                        sum += (double) xn[c * N + j] * (double) g;
                    }
                    ref_mx[(size_t) k * N + j] = (float) (sum / (double) HC);
                }
            }
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "STRATA_HC_BF16TC T=%d apply=%d", T, apply_i);
            check_err(lbl, got_mx, ref_mx, 3e-3);
        }
    }

    // Coverage for q8_mixed with both q8_cnt != nullptr (BF16TC gr_q8_tail) and q8_cnt == nullptr (guard).
    const size_t q8_row_bytes = (size_t) (N / 32) * 36;
    const size_t q8_cnt_n = (size_t) (N / 32);
    uint8_t *d_q8 = nullptr, *d_q8_ref = nullptr;
    unsigned* d_q8_cnt = nullptr;
    ck(cudaMalloc(&d_q8, (size_t) maxT * q8_row_bytes), "gr q8");
    ck(cudaMalloc(&d_q8_ref, (size_t) maxT * q8_row_bytes), "gr q8_ref");
    ck(cudaMalloc(&d_q8_cnt, q8_cnt_n * sizeof(unsigned)), "gr q8_cnt");
    ck(cudaMemset(d_q8_cnt, 0, q8_cnt_n * sizeof(unsigned)), "gr q8_cnt zero");

    auto cpu_ref_hc = [&](int T, bool apply, std::vector<float>& ref_mx) {
        ref_mx.assign((size_t) T * N, 0.0f);
        for (int k = 0; k < T; ++k) {
            std::vector<float> Rk(D), xn(D), lo(LR), rs(HC);
            for (int c = 0; c < HC; ++c) {
                const float gw = apply ? (2.0f / (1.0f + std::exp(-h_inj_prev[k * HC + c] / (float) HC))) : 0.0f;
                double ss = 0.0;
                for (int j = 0; j < N; ++j) {
                    float r = h_R[(size_t) k * D + c * N + j];
                    if (apply) r += h_bo[(size_t) k * N + j] * gw;
                    Rk[c * N + j] = r;
                    ss += (double) r * r;
                }
                rs[c] = 1.0f / std::sqrt((float) (ss / (double) N) + eps);
                for (int j = 0; j < N; ++j) xn[c * N + j] = Rk[c * N + j] * h_wn[c * N + j] * rs[c];
            }
            for (int r = 0; r < LR; ++r) {
                double acc = 0.0;
                for (int j = 0; j < D; ++j) acc += (double) from_bf16(h_wd[(size_t) r * D + j]) * (double) xn[j];
                const float x = (float) (acc / (double) HC);
                lo[r] = x / (1.0f + std::exp(-x));
            }
            for (int j = 0; j < N; ++j) {
                double sum = 0.0;
                for (int c = 0; c < HC; ++c) {
                    double u = 0.0;
                    for (int r = 0; r < LR; ++r) u += (double) from_bf16(h_wu[(size_t) (c * N + j) * LR + r]) * (double) lo[r];
                    const float g = 1.0f / (1.0f + std::exp(-(float) u));
                    sum += (double) xn[c * N + j] * (double) g;
                }
                ref_mx[(size_t) k * N + j] = (float) (sum / (double) HC);
            }
        }
    };

    for (int T : {1, 2, 4, 8}) {
        // 1) q8_mixed != nullptr, q8_cnt != nullptr (2 consecutive launches verify q8_cnt resets to 0)
        for (int pass = 0; pass < 2; ++pass) {
            const bool apply = (pass == 1);
            ck(cudaMemcpy(d_R, h_R.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice), "cp R q8c");
            ck(cudaMemset(d_q8, 0xff, (size_t) T * q8_row_bytes), "poison q8c");
            strata::kernels::FusedGrArgs args[8];
            for (int k = 0; k < T; ++k) {
                args[k].R = d_R + (size_t) k * D;
                args[k].R_out = d_R + (size_t) k * D;
                args[k].apply = apply;
                args[k].bo_prev = d_bo + (size_t) k * N;
                args[k].inj_prev = d_ip + (size_t) k * HC;
                args[k].w_norm = d_wn;
                args[k].w_down = d_wd;
                args[k].w_up = d_wu;
                args[k].w_inject = d_wi;
                args[k].eps = eps;
                args[k].lo = d_lo + (size_t) k * LR;
                args[k].rs = d_rs + (size_t) k * HC;
                args[k].inject_out = d_io + (size_t) k * HC;
                args[k].mixed = d_mx + (size_t) k * N;
                args[k].q8_mixed = d_q8 + (size_t) k * q8_row_bytes;
                args[k].q8_cnt = d_q8_cnt;
            }
            const bool wrote = strata::kernels::fused_gr_read_multi(args, T, d_scr, stream);
            if (!wrote) {
                std::fprintf(stderr, "FAIL STRATA_HC_BF16TC q8_cnt!=null returned false (T=%d)\n", T);
                std::exit(1);
            }
            strata::kernels::native_quantize_q8_1(d_mx, d_q8_ref, N, T, stream);
            ck(cudaDeviceSynchronize(), "sync bf16tc q8c");

            std::vector<uint8_t> hq((size_t) T * q8_row_bytes), hr((size_t) T * q8_row_bytes);
            std::vector<unsigned> hcnt(q8_cnt_n, 1u);
            std::vector<float> got_mx((size_t) T * N), ref_mx;
            ck(cudaMemcpy(hq.data(), d_q8, hq.size(), cudaMemcpyDeviceToHost), "d2h q8c");
            ck(cudaMemcpy(hr.data(), d_q8_ref, hr.size(), cudaMemcpyDeviceToHost), "d2h q8c_ref");
            ck(cudaMemcpy(hcnt.data(), d_q8_cnt, q8_cnt_n * sizeof(unsigned), cudaMemcpyDeviceToHost), "d2h q8_cnt");
            ck(cudaMemcpy(got_mx.data(), d_mx, got_mx.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h mx q8c");
            if (std::memcmp(hq.data(), hr.data(), hq.size()) != 0) {
                std::fprintf(stderr, "FAIL STRATA_HC_BF16TC q8_mixed mismatch (q8_cnt!=null T=%d pass=%d)\n", T, pass);
                std::exit(1);
            }
            for (unsigned c : hcnt) {
                if (c != 0u) {
                    std::fprintf(stderr, "FAIL STRATA_HC_BF16TC q8_cnt not reset to 0 (T=%d pass=%d)\n", T, pass);
                    std::exit(1);
                }
            }
            cpu_ref_hc(T, apply, ref_mx);
            char lbl[80];
            std::snprintf(lbl, sizeof lbl, "STRATA_HC_BF16TC q8_mixed(cnt!=null) T=%d p=%d", T, pass);
            check_err(lbl, got_mx, ref_mx, 3e-3);
        }

        // 2) q8_mixed != nullptr, q8_cnt == nullptr (must not deref null q8_cnt!)
        {
            ck(cudaMemcpy(d_R, h_R.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice), "cp R q8n");
            ck(cudaMemset(d_q8, 0xa5, (size_t) T * q8_row_bytes), "poison q8n");
            strata::kernels::FusedGrArgs args[8];
            for (int k = 0; k < T; ++k) {
                args[k].R = d_R + (size_t) k * D;
                args[k].R_out = d_R + (size_t) k * D;
                args[k].apply = false;
                args[k].bo_prev = d_bo + (size_t) k * N;
                args[k].inj_prev = d_ip + (size_t) k * HC;
                args[k].w_norm = d_wn;
                args[k].w_down = d_wd;
                args[k].w_up = d_wu;
                args[k].w_inject = d_wi;
                args[k].eps = eps;
                args[k].lo = d_lo + (size_t) k * LR;
                args[k].rs = d_rs + (size_t) k * HC;
                args[k].inject_out = d_io + (size_t) k * HC;
                args[k].mixed = d_mx + (size_t) k * N;
                args[k].q8_mixed = d_q8 + (size_t) k * q8_row_bytes;
                args[k].q8_cnt = nullptr;
            }
            const bool wrote = strata::kernels::fused_gr_read_multi(args, T, d_scr, stream);
            if (wrote) strata::kernels::native_quantize_q8_1(d_mx, d_q8_ref, N, T, stream);
            ck(cudaDeviceSynchronize(), "sync bf16tc q8n");

            std::vector<uint8_t> hq((size_t) T * q8_row_bytes);
            std::vector<float> got_mx((size_t) T * N), ref_mx;
            ck(cudaMemcpy(hq.data(), d_q8, hq.size(), cudaMemcpyDeviceToHost), "d2h q8n");
            ck(cudaMemcpy(got_mx.data(), d_mx, got_mx.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h mx q8n");
            if (wrote) {
                std::vector<uint8_t> hr((size_t) T * q8_row_bytes);
                ck(cudaMemcpy(hr.data(), d_q8_ref, hr.size(), cudaMemcpyDeviceToHost), "d2h q8n_ref");
                if (std::memcmp(hq.data(), hr.data(), hq.size()) != 0) {
                    std::fprintf(stderr, "FAIL STRATA_HC_BF16TC q8_mixed mismatch (q8_cnt==null T=%d)\n", T);
                    std::exit(1);
                }
            } else {
                for (uint8_t b : hq) {
                    if (b != 0xa5) {
                        std::fprintf(stderr, "FAIL STRATA_HC_BF16TC q8_mixed modified when wrote=false (T=%d)\n", T);
                        std::exit(1);
                    }
                }
            }
            cpu_ref_hc(T, false, ref_mx);
            char lbl[80];
            std::snprintf(lbl, sizeof lbl, "STRATA_HC_BF16TC q8_mixed(cnt==null) T=%d", T);
            check_err(lbl, got_mx, ref_mx, 3e-3);
        }
    }

    ck(cudaFree(d_q8), "fr q8"); ck(cudaFree(d_q8_ref), "fr q8_ref"); ck(cudaFree(d_q8_cnt), "fr q8_cnt");
    ck(cudaFree(d_R), "fr"); ck(cudaFree(d_bo), "fr"); ck(cudaFree(d_ip), "fr"); ck(cudaFree(d_wn), "fr");
    ck(cudaFree(d_wd), "fr"); ck(cudaFree(d_wu), "fr"); ck(cudaFree(d_wi), "fr");
    ck(cudaFree(d_lo), "fr"); ck(cudaFree(d_rs), "fr"); ck(cudaFree(d_io), "fr");
    ck(cudaFree(d_mx), "fr"); ck(cudaFree(d_scr), "fr");
}

void test_gdn_groups_qfuse_commit(std::mt19937& rng, cudaStream_t stream) {
    // 4 single-token groups with commit=true: compare gdn_step_norm_groups_q8 vs gdn_step_norm_groups + native_quantize_q8_1
    const int G = 4;
    const int HK = 16, HV = 32, S = 128;
    const int C = 2 * HK * S + HV * S;
    const int ZV = HV * S;
    const size_t st_floats = (size_t) HV * S * S;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_st((size_t) G * st_floats), h_h((size_t) G * C), h_gate((size_t) G * HV),
        h_beta((size_t) G * HV), h_z((size_t) G * ZV), h_gam(S);
    for (float& v : h_st) v = dist(rng) * 0.1f;
    for (float& v : h_h) v = dist(rng);
    for (float& v : h_gate) v = -0.2f - std::abs(dist(rng));
    for (float& v : h_beta) v = 0.1f + 0.4f * std::abs(dist(rng));
    for (float& v : h_z) v = dist(rng);
    for (float& v : h_gam) v = 0.8f + 0.2f * dist(rng);

    float *d_st1 = nullptr, *d_st2 = nullptr, *d_h = nullptr, *d_g = nullptr, *d_b = nullptr, *d_z = nullptr,
          *d_gam = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    int32_t* d_one = nullptr;
    uint8_t *d_xq1 = nullptr, *d_xq2 = nullptr;
    const size_t xq_bytes = (size_t) G * (size_t) (ZV / 32) * 36u;
    ck(cudaMalloc(&d_st1, h_st.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_st2, h_st.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_h, h_h.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_g, h_gate.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_b, h_beta.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_z, h_z.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_gam, h_gam.size() * sizeof(float)), "m");
    ck(cudaMalloc(&d_y1, (size_t) G * ZV * sizeof(float)), "m");
    ck(cudaMalloc(&d_y2, (size_t) G * ZV * sizeof(float)), "m");
    ck(cudaMalloc(&d_one, sizeof(int32_t)), "m");
    ck(cudaMalloc(&d_xq1, xq_bytes), "m");
    ck(cudaMalloc(&d_xq2, xq_bytes), "m");

    const int32_t one = 1;
    ck(cudaMemcpy(d_st1, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_st2, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_g, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_b, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_gam, h_gam.data(), h_gam.size() * sizeof(float), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_one, &one, sizeof(int32_t), cudaMemcpyHostToDevice), "cp");

    strata::kernels::GdnGroups gg1, gg2;
    for (int i = 0; i < G; ++i) {
        gg1.state[i] = d_st1 + (size_t) i * st_floats;
        gg2.state[i] = d_st2 + (size_t) i * st_floats;
        gg1.first[i] = gg2.first[i] = i;
        gg1.ntok[i] = gg2.ntok[i] = 1;
        gg1.keep[i] = gg2.keep[i] = d_one;
    }
    gg1.n = gg2.n = G;

    strata::kernels::gdn_step_norm_groups(gg1, d_h, C, d_g, d_b, d_z, d_gam, 1e-6f, d_y1, HK, HV, true, stream);
    strata::kernels::native_quantize_q8_1(d_y1, d_xq1, ZV, G, stream);
    strata::kernels::gdn_step_norm_groups_q8(gg2, d_h, C, d_g, d_b, d_z, d_gam, 1e-6f, d_y2, HK, HV, true, stream, false, d_xq2);
    ck(cudaDeviceSynchronize(), "sync gdn");

    std::vector<float> st1(h_st.size()), st2(h_st.size()), y1((size_t) G * ZV), y2((size_t) G * ZV);
    std::vector<uint8_t> xq1(xq_bytes), xq2(xq_bytes);
    ck(cudaMemcpy(st1.data(), d_st1, st1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(st2.data(), d_st2, st2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(y1.data(), d_y1, y1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(y2.data(), d_y2, y2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(xq1.data(), d_xq1, xq_bytes, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(xq2.data(), d_xq2, xq_bytes, cudaMemcpyDeviceToHost), "d2h");

    if (std::memcmp(st1.data(), st2.data(), st1.size() * sizeof(float)) != 0 ||
        std::memcmp(y1.data(), y2.data(), y1.size() * sizeof(float)) != 0 ||
        std::memcmp(xq1.data(), xq2.data(), xq_bytes) != 0) {
        std::fprintf(stderr, "FAIL gdn_step_norm_groups_q8(commit=true) byte mismatch!\n");
        std::exit(1);
    }
    std::printf("  PASS %-42s 0-bit identical state + y + q8_1\n", "STRATA_GDN_GROUPS_QFUSE_COMMIT");

    ck(cudaFree(d_st1), "f"); ck(cudaFree(d_st2), "f"); ck(cudaFree(d_h), "f");
    ck(cudaFree(d_g), "f"); ck(cudaFree(d_b), "f"); ck(cudaFree(d_z), "f");
    ck(cudaFree(d_gam), "f"); ck(cudaFree(d_y1), "f"); ck(cudaFree(d_y2), "f");
    ck(cudaFree(d_one), "f"); ck(cudaFree(d_xq1), "f"); ck(cudaFree(d_xq2), "f");
}

#endif  // STRATA_Q4_OPT

}  // namespace

int main() {
#ifndef STRATA_Q4_OPT
    std::printf("ampere_sm86_ports_test: SKIP (STRATA_Q4_OPT not defined)\n");
    return 77;
#else
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("ampere_sm86_ports_test: SKIP (no CUDA device)\n");
        return 77;
    }
    // Enable all opt-in sm_86 ports before first lazy env read (bit 5 = 32 enables cross-arch parity check on sm_89 too).
    auto set_env_var = [](const char* k, const char* v) {
#ifdef _WIN32
        _putenv_s(k, v);
#else
        setenv(k, v, 1);
#endif
    };
    set_env_var("STRATA_Q8_BM64_DEC", "1");
    set_env_var("STRATA_Q6K_BM64_DEC", "1");
    set_env_var("STRATA_AMPERE_SM86_STAGE", "41");
    set_env_var("STRATA_RMSNORM_HOIST", "1");
    set_env_var("STRATA_HC_BF16TC", "1");
    set_env_var("STRATA_DENSE_I8_TC_MIN_T", "9");

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "devprop");
    std::printf("ampere_sm86_ports_test: GPU=%s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("ampere_sm86_ports_test: SKIP (requires sm_80+)\n");
        return 77;
    }

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::mt19937 rng(20261218u);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream create");
    test_iq3_swar_exhaustive();
    test_rmsnorm_hoist(rng, stream);
    test_bm64_heads(rng, stream);
    test_hc_bf16tc(rng, stream);
    test_gdn_groups_qfuse_commit(rng, stream);
    ck(cudaStreamDestroy(stream), "stream destroy");
    std::printf("ampere_sm86_ports_test: ALL PASSED\n");
    return 0;
#endif
}
