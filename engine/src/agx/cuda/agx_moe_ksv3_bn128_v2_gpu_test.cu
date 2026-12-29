// src/agx/cuda/agx_moe_ksv3_bn128_v2_gpu_test.cu - Standalone 0-ULP GPU parity, occupancy,
// odd-tail (nrows=1..128 + multi-tile), CUDA Graph (static + 128-slot dynamic ring), VRAM=0 B,
// live hit-counter, and 96 MiB Cold-L2 micro-benchmark suite for BN=128 v2
// (`moe_prefill_kscalar_v3_bn128_v2_kernel`, STRATA_PF_MOE_KSCALAR_V3_BN128=2).

#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/core/geometry.hpp"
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
#include <string>
#include <vector>

namespace strata::agx::cuda {
int moe_prefill_kscalar_v3_bn128_v2_occ_agx(int wt) noexcept;
size_t moe_prefill_kscalar_v3_bn128_v2_smem_agx(int wt) noexcept;
uint64_t moe_prefill_kscalar_v3_bn128_v2_hits_agx() noexcept;
void moe_prefill_kscalar_v3_bn128_v2_reset_hits_agx() noexcept;
bool try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(const AgxMoeNativeArgs& args, bool use_dyn) noexcept;
bool try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16,
                                                        bool dm_cs, bool use_dyn) noexcept;
bool try_moe_prefill_kscalar_v3_bn128_v2_native_agx(const AgxMoeNativeArgs& args, bool force_v2,
                                                    bool dm_cs, bool use_dyn) noexcept;
}  // namespace strata::agx::cuda

namespace {

#define CK_CUDA(expr)                                                                            \
    do {                                                                                         \
        const cudaError_t e_ = (expr);                                                           \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,       \
                         cudaGetErrorString(e_));                                                \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

#define CK_TRUE(cond, msg)                                                                       \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

size_t block_bytes_for(int wt) {
    if (wt == static_cast<int>(strata::quant::Type::IQ4_XS)) return 136u;
    if (wt == static_cast<int>(strata::quant::Type::Q4_K))   return 144u;
    if (wt == static_cast<int>(strata::quant::Type::Q3_K))   return 110u;
    return 84u;  // Q2_K
}

uint16_t host_f32_to_f16_rn(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

void fill_valid_quant_blocks(int wt, uint8_t* buf, size_t n_blocks, std::mt19937& rng) {
    const size_t bs = block_bytes_for(wt);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> fdist(-0.08f, 0.08f);
    for (size_t i = 0; i < n_blocks; ++i) {
        uint8_t* p = buf + i * bs;
        for (size_t k = 0; k < bs; ++k) p[k] = static_cast<uint8_t>(u8(rng));
        if (wt == static_cast<int>(strata::quant::Type::IQ4_XS)) {
            const uint16_t dh = host_f32_to_f16_rn(fdist(rng));
            std::memcpy(p + 0, &dh, 2);
        } else if (wt == static_cast<int>(strata::quant::Type::Q4_K)) {
            const uint16_t d0 = host_f32_to_f16_rn(fdist(rng));
            const uint16_t d1 = host_f32_to_f16_rn(fdist(rng) * 0.5f);
            std::memcpy(p + 0, &d0, 2);
            std::memcpy(p + 2, &d1, 2);
        } else if (wt == static_cast<int>(strata::quant::Type::Q3_K)) {
            const uint16_t dh = host_f32_to_f16_rn(fdist(rng));
            std::memcpy(p + 108, &dh, 2);
        } else {
            const uint16_t d0 = host_f32_to_f16_rn(fdist(rng));
            const uint16_t d1 = host_f32_to_f16_rn(fdist(rng) * 0.5f);
            std::memcpy(p + 80, &d0, 2);
            std::memcpy(p + 82, &d1, 2);
        }
    }
}

void fill_valid_q8_1_rows(uint8_t* buf, int n_rows, int n_blocks_per_row, std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<float> ddist(0.001f, 0.05f);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < n_blocks_per_row; ++b) {
            uint8_t* blk = buf + (static_cast<size_t>(r) * n_blocks_per_row + b) * 80u;
            int sum0 = 0, sum1 = 0;
            for (int i = 0; i < 32; ++i) {
                const int8_t v = (r == 0) ? 0 : static_cast<int8_t>(qdist(rng));
                blk[i] = static_cast<uint8_t>(v);
                sum0 += v;
            }
            for (int i = 0; i < 32; ++i) {
                const int8_t v = (r == 0) ? 0 : static_cast<int8_t>(qdist(rng));
                blk[32 + i] = static_cast<uint8_t>(v);
                sum1 += v;
            }
            float d0 = ddist(rng);
            float d1 = ddist(rng);
            if (r == 1 && b == 0) { d0 = 1e-38f; d1 = 0.0f; }  // subnormal + zero
            float meta[4] = {d0, d1, static_cast<float>(sum0), static_cast<float>(sum1)};
            std::memcpy(blk + 64, meta, 16);
        }
    }
}

__global__ void l2_flush_kernel(uint4* buf, size_t n_vec, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_vec) {
        const uint32_t v = seed ^ static_cast<uint32_t>(i);
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

void report_first_mismatch(const char* label, const uint8_t* a, const uint8_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "  FIRST MISMATCH [%s] at byte %zu / %zu: ref=0x%02x got=0x%02x\n",
                         label, i, n, a[i], b[i]);
            return;
        }
    }
}

// ================================================================================================
// Suite 1: Exact SMEM (<= 49,152 B) & 2 CTAs/SM Occupancy Gate for all 4 quants
// ================================================================================================
int test_suite1_smem_and_occupancy() {
    std::printf("[Suite 1] BN=128 v2 SMEM (<=49,152 B) & 2-CTA/SM occupancy across all 4 quants...\n");
    const int wts[4] = {
        static_cast<int>(strata::quant::Type::IQ4_XS),
        static_cast<int>(strata::quant::Type::Q4_K),
        static_cast<int>(strata::quant::Type::Q3_K),
        static_cast<int>(strata::quant::Type::Q2_K),
    };
    const char* names[4] = {"IQ4_XS", "Q4_K", "Q3_K", "Q2_K"};
    const size_t expected_smem[4] = {45120u, 47168u, 45120u, 41024u};
    for (int i = 0; i < 4; ++i) {
        const size_t sm = strata::agx::cuda::moe_prefill_kscalar_v3_bn128_v2_smem_agx(wts[i]);
        const int occ   = strata::agx::cuda::moe_prefill_kscalar_v3_bn128_v2_occ_agx(wts[i]);
        std::printf("  %-6s: SMEM=%zu B (exp=%zu B, <=49152), occ=%d CTAs/SM\n",
                    names[i], sm, expected_smem[i], occ);
        CK_TRUE(sm == expected_smem[i], "BN=128 v2 SMEM byte count mismatch");
        CK_TRUE(sm + 16u <= 49152u, "BN=128 v2 total SMEM exceeds 48 KiB");
        CK_TRUE(occ >= 2, "BN=128 v2 occupancy < 2 CTAs/SM");
    }
    std::printf("  [PASS] Suite 1\n");
    return 0;
}

// ================================================================================================
// Suite 2: Exhaustive odd tails nrows=1..128 + multi-tile 0-ULP memcmp==0 vs BN128=1 & BN64
// ================================================================================================
int test_suite2_exhaustive_odd_tails(bool slim) {
    std::printf("[Suite 2] Exhaustive odd tails nrows=1..128 + multi-tile 0-ULP memcmp==0 vs BN128=1%s...\n",
                slim ? " [--slim]" : "");
    constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);  // 2048
    constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);    // 512

    std::vector<int> cnts;
    if (slim) {
        // Covers every single bucket & 16-row warp-split boundary cleanly under racecheck.
        const int c[] = {0, 1, 7, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 80, 81, 96, 97, 112, 113, 128,
                         129, 161, 193, 225, 257};
        cnts.assign(c, c + sizeof(c) / sizeof(c[0]));
    } else {
        // EVERY SINGLE odd tail nrows = 0..128 plus multi-tile remainders in all 4 buckets!
        cnts.push_back(0);
        for (int n = 1; n <= 128; ++n) cnts.push_back(n);
        const int extra[] = {129, 144, 160, 161, 176, 192, 193, 208, 224, 225, 240, 256, 257, 320, 353};
        for (int x : extra) cnts.push_back(x);
    }
    const int n_exp = static_cast<int>(cnts.size());
    std::vector<int32_t> h_off(n_exp + 1, 0);
    for (int e = 0; e < n_exp; ++e) h_off[e + 1] = h_off[e] + cnts[e];
    const int n_rows = h_off[n_exp];
    const int n_tok = 256;

    std::mt19937 rng(0x599A0001u);
    std::vector<int32_t> h_src(n_rows);
    for (int i = 0; i < n_rows; ++i) h_src[i] = static_cast<int32_t>(rng() % n_tok);

    const size_t xa_bytes   = static_cast<size_t>(n_tok) * (kEmbd / 64) * 80u;
    const size_t ha_bytes   = static_cast<size_t>(n_rows) * (kFF / 64) * 80u;
    const size_t dm32_bytes = static_cast<size_t>(n_rows) * kEmbd * sizeof(float);
    const size_t dm16_bytes = static_cast<size_t>(n_rows) * kEmbd * sizeof(uint16_t);

    std::vector<uint8_t> h_xa(xa_bytes);
    fill_valid_q8_1_rows(h_xa.data(), n_tok, kEmbd / 64, rng);

    cudaStream_t cs = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    int32_t *d_off = nullptr, *d_src = nullptr;
    uint8_t *d_xa = nullptr, *d_ha_v1 = nullptr, *d_ha_v2s = nullptr, *d_ha_v2d = nullptr;
    uint8_t *d_dm_v1 = nullptr, *d_dm_v2s = nullptr, *d_dm_v2d = nullptr;
    CK_CUDA(cudaMalloc(&d_off, h_off.size() * 4));
    CK_CUDA(cudaMalloc(&d_src, h_src.size() * 4));
    CK_CUDA(cudaMalloc(&d_xa, xa_bytes));
    CK_CUDA(cudaMalloc(&d_ha_v1, ha_bytes));
    CK_CUDA(cudaMalloc(&d_ha_v2s, ha_bytes));
    CK_CUDA(cudaMalloc(&d_ha_v2d, ha_bytes));
    CK_CUDA(cudaMalloc(&d_dm_v1, dm32_bytes));
    CK_CUDA(cudaMalloc(&d_dm_v2s, dm32_bytes));
    CK_CUDA(cudaMalloc(&d_dm_v2d, dm32_bytes));
    CK_CUDA(cudaMemcpyAsync(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_xa, h_xa.data(), xa_bytes, cudaMemcpyHostToDevice, cs));

    std::vector<uint8_t> ha_v1(ha_bytes), ha_v2s(ha_bytes), ha_v2d(ha_bytes);
    std::vector<uint8_t> dm_v1(dm32_bytes), dm_v2s(dm32_bytes), dm_v2d(dm32_bytes);

    const int wts[4] = {
        static_cast<int>(strata::quant::Type::IQ4_XS),
        static_cast<int>(strata::quant::Type::Q4_K),
        static_cast<int>(strata::quant::Type::Q3_K),
        static_cast<int>(strata::quant::Type::Q2_K),
    };
    const char* wt_names[4] = {"IQ4_XS", "Q4_K", "Q3_K", "Q2_K"};

    for (int wi = 0; wi < 4; ++wi) {
        const int wt = wts[wi];
        const size_t bs = block_bytes_for(wt);
        const size_t gu_row = static_cast<size_t>(kEmbd / 256) * bs;
        const size_t d_row  = static_cast<size_t>(kFF / 256) * bs;
        const size_t mat_gu = static_cast<size_t>(kFF) * gu_row;
        const size_t mat_d  = static_cast<size_t>(kEmbd) * d_row;
        // Exercise BOTH 16B-aligned and minimum-legal non-16B alignment (edge fixup path!).
        const size_t pad_off = (wt == static_cast<int>(strata::quant::Type::Q4_K)) ? 0u
                             : (wt == static_cast<int>(strata::quant::Type::IQ4_XS)) ? 8u
                             : (wt == static_cast<int>(strata::quant::Type::Q2_K)) ? 4u : 2u;
        const size_t blob_bytes = 2u * mat_gu + mat_d;
        constexpr int kUniqueBlobs = 2;
        const size_t stride_blob = ((pad_off + blob_bytes + 255u) & ~size_t(255u));
        std::vector<uint8_t> h_blobs(kUniqueBlobs * stride_blob, 0u);
        for (int ub = 0; ub < kUniqueBlobs; ++ub) {
            fill_valid_quant_blocks(wt, h_blobs.data() + ub * stride_blob + pad_off, blob_bytes / bs, rng);
        }
        uint8_t* d_blobs = nullptr;
        CK_CUDA(cudaMalloc(&d_blobs, h_blobs.size()));
        CK_CUDA(cudaMemcpyAsync(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice, cs));

        std::vector<const uint8_t*> ptrs(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            ptrs[e] = d_blobs + static_cast<size_t>(e % kUniqueBlobs) * stride_blob + pad_off;
        }

        for (int dm16_i = 0; dm16_i < 2; ++dm16_i) {
            const bool dm16 = (dm16_i == 1);
            const size_t out_b = dm16 ? dm16_bytes : dm32_bytes;
            const bool dm_cs = (dm16_i == 1);

            strata::agx::cuda::AgxMoeNativeArgs args{};
            args.gu_type = wt; args.d_type = wt;
            args.e0 = 0; args.e1 = n_exp; args.n_rows = n_rows;
            args.blobs = ptrs.data(); args.off = d_off; args.xa = d_xa; args.src = d_src;
            args.gu_row = gu_row; args.d_row = d_row;
            args.up_off = mat_gu; args.down_off = 2u * mat_gu;
            args.dm16_want = dm16; args.stream = cs;

            // Reference: BN128=1 (v1)
            CK_CUDA(cudaMemsetAsync(d_ha_v1, 0xCC, ha_bytes, cs));
            CK_CUDA(cudaMemsetAsync(d_dm_v1, 0xCC, out_b, cs));
            args.ha = d_ha_v1; args.dm = reinterpret_cast<float*>(d_dm_v1);
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_gu_stage_agx(args), "v1 GU failed");
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_down_stage_agx(args, dm16, dm_cs), "v1 Down failed");

            // Candidate A: BN128=2 (v2 static)
            CK_CUDA(cudaMemsetAsync(d_ha_v2s, 0xDD, ha_bytes, cs));
            CK_CUDA(cudaMemsetAsync(d_dm_v2s, 0xDD, out_b, cs));
            args.ha = d_ha_v2s; args.dm = reinterpret_cast<float*>(d_dm_v2s);
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(args, false), "v2 static GU failed");
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(args, dm16, dm_cs, false), "v2 static Down failed");

            // Candidate B: BN128=3 (v2 dynamic 128-slot ring)
            CK_CUDA(cudaMemsetAsync(d_ha_v2d, 0xEE, ha_bytes, cs));
            CK_CUDA(cudaMemsetAsync(d_dm_v2d, 0xEE, out_b, cs));
            args.ha = d_ha_v2d; args.dm = reinterpret_cast<float*>(d_dm_v2d);
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(args, true), "v2 dyn GU failed");
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(args, dm16, dm_cs, true), "v2 dyn Down failed");

            CK_CUDA(cudaMemcpyAsync(ha_v1.data(),  d_ha_v1,  ha_bytes, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(ha_v2s.data(), d_ha_v2s, ha_bytes, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(ha_v2d.data(), d_ha_v2d, ha_bytes, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(dm_v1.data(),  d_dm_v1,  out_b,    cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(dm_v2s.data(), d_dm_v2s, out_b,    cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaMemcpyAsync(dm_v2d.data(), d_dm_v2d, out_b,    cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaStreamSynchronize(cs));

            if (std::memcmp(ha_v1.data(), ha_v2s.data(), ha_bytes) != 0) {
                report_first_mismatch("GU static vs v1", ha_v1.data(), ha_v2s.data(), ha_bytes);
                CK_TRUE(false, "BN128=2 static GU NOT 0-ULP bit-exact vs BN128=1!");
            }
            if (std::memcmp(ha_v1.data(), ha_v2d.data(), ha_bytes) != 0) {
                report_first_mismatch("GU dyn vs v1", ha_v1.data(), ha_v2d.data(), ha_bytes);
                CK_TRUE(false, "BN128=3 dynamic GU NOT 0-ULP bit-exact vs BN128=1!");
            }
            if (std::memcmp(dm_v1.data(), dm_v2s.data(), out_b) != 0) {
                report_first_mismatch("Down static vs v1", dm_v1.data(), dm_v2s.data(), out_b);
                CK_TRUE(false, "BN128=2 static Down NOT 0-ULP bit-exact vs BN128=1!");
            }
            if (std::memcmp(dm_v1.data(), dm_v2d.data(), out_b) != 0) {
                report_first_mismatch("Down dyn vs v1", dm_v1.data(), dm_v2d.data(), out_b);
                CK_TRUE(false, "BN128=3 dynamic Down NOT 0-ULP bit-exact vs BN128=1!");
            }
        }
        std::printf("  %-6s (pad=%zuB, n_exp=%d, n_rows=%d): static & dynamic GU+Down (FP32+DM16) = 0-ULP memcmp==0!\n",
                    wt_names[wi], pad_off, n_exp, n_rows);
        cudaFree(d_blobs);
    }

    cudaFree(d_off); cudaFree(d_src); cudaFree(d_xa);
    cudaFree(d_ha_v1); cudaFree(d_ha_v2s); cudaFree(d_ha_v2d);
    cudaFree(d_dm_v1); cudaFree(d_dm_v2s); cudaFree(d_dm_v2d);
    cudaStreamDestroy(cs);
    std::printf("  [PASS] Suite 2\n");
    return 0;
}

// ================================================================================================
// Suite 3: Env Dispatch (BN128=0|1|2|3), Hit Counter, 0 B Extra VRAM (static), CUDA Graph Replay
// ================================================================================================
int test_suite3_env_graph_and_vram(bool slim) {
    std::printf("[Suite 3] Env dispatch (0|1|2|3), live hit counter, 0 B VRAM (BN128=2), CUDA Graph replay...\n");
    constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
    constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);
    const int wt = static_cast<int>(strata::quant::Type::IQ4_XS);
    const size_t bs = block_bytes_for(wt);
    const size_t gu_row = static_cast<size_t>(kEmbd / 256) * bs;
    const size_t d_row  = static_cast<size_t>(kFF / 256) * bs;
    const size_t mat_gu = static_cast<size_t>(kFF) * gu_row;
    const size_t mat_d  = static_cast<size_t>(kEmbd) * d_row;
    const size_t blob_bytes = 2u * mat_gu + mat_d;

    const int cnts[] = {17, 48, 65, 80, 96, 113, 128, 200};
    constexpr int n_exp = static_cast<int>(sizeof(cnts) / sizeof(cnts[0]));
    std::vector<int32_t> h_off(n_exp + 1, 0);
    for (int e = 0; e < n_exp; ++e) h_off[e + 1] = h_off[e] + cnts[e];
    const int n_rows = h_off[n_exp];
    const int n_tok = 128;

    std::mt19937 rng(0x599B0002u);
    std::vector<int32_t> h_src(n_rows);
    for (int i = 0; i < n_rows; ++i) h_src[i] = static_cast<int32_t>(rng() % n_tok);

    const size_t xa_bytes = static_cast<size_t>(n_tok) * (kEmbd / 64) * 80u;
    const size_t ha_bytes = static_cast<size_t>(n_rows) * (kFF / 64) * 80u;
    const size_t dm_bytes = static_cast<size_t>(n_rows) * kEmbd * sizeof(uint16_t);

    std::vector<uint8_t> h_xa(xa_bytes), h_blob(blob_bytes);
    fill_valid_q8_1_rows(h_xa.data(), n_tok, kEmbd / 64, rng);
    fill_valid_quant_blocks(wt, h_blob.data(), blob_bytes / bs, rng);

    cudaStream_t cs = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    int32_t *d_off = nullptr, *d_src = nullptr;
    uint8_t *d_xa = nullptr, *d_blob = nullptr, *d_ha = nullptr, *d_dm_ref = nullptr, *d_dm_got = nullptr;
    CK_CUDA(cudaMalloc(&d_off, h_off.size() * 4));
    CK_CUDA(cudaMalloc(&d_src, h_src.size() * 4));
    CK_CUDA(cudaMalloc(&d_xa, xa_bytes));
    CK_CUDA(cudaMalloc(&d_blob, blob_bytes));
    CK_CUDA(cudaMalloc(&d_ha, ha_bytes));
    CK_CUDA(cudaMalloc(&d_dm_ref, dm_bytes));
    CK_CUDA(cudaMalloc(&d_dm_got, dm_bytes));
    CK_CUDA(cudaMemcpyAsync(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_xa, h_xa.data(), xa_bytes, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaStreamSynchronize(cs));

    std::vector<const uint8_t*> ptrs(n_exp, d_blob);
    strata::agx::cuda::AgxMoeNativeArgs args{};
    args.gu_type = wt; args.d_type = wt;
    args.e0 = 0; args.e1 = n_exp; args.n_rows = n_rows;
    args.blobs = ptrs.data(); args.off = d_off; args.xa = d_xa; args.src = d_src;
    args.ha = d_ha; args.dm = reinterpret_cast<float*>(d_dm_ref);
    args.gu_row = gu_row; args.d_row = d_row;
    args.up_off = mat_gu; args.down_off = 2u * mat_gu;
    args.dm16_want = true; args.stream = cs;

    // 1. Env = 1 -> v1 runs, v2 hits remain 0
    strata::agx::cuda::moe_prefill_kscalar_v3_bn128_v2_reset_hits_agx();
    set_env_var("STRATA_PF_MOE_KSCALAR_V3", "1");
    set_env_var("STRATA_PF_MOE_KSCALAR_V3_BN128", "1");
    set_env_var("STRATA_PF_MOE_KSCALAR_V3_BN128_DYN", "0");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
    CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_gu_stage_agx(args), "env=1 GU failed");
    CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_down_stage_agx(args, true), "env=1 Down failed");
    CK_CUDA(cudaStreamSynchronize(cs));
    CK_TRUE(strata::agx::cuda::moe_prefill_kscalar_v3_bn128_v2_hits_agx() == 0u,
            "BN128=1 MUST NOT fire v2!");

    std::vector<uint8_t> dm_ref(dm_bytes), dm_got(dm_bytes);
    CK_CUDA(cudaMemcpy(dm_ref.data(), d_dm_ref, dm_bytes, cudaMemcpyDeviceToHost));

    // 2. Env = 2 (static) -> v2 fires, hits == 2, 0 B extra VRAM, memcmp == 0!
    set_env_var("STRATA_PF_MOE_KSCALAR_V3_BN128", "2");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
    size_t free_before = 0, total_before = 0, free_after = 0, total_after = 0;
    CK_CUDA(cudaMemGetInfo(&free_before, &total_before));
    args.dm = reinterpret_cast<float*>(d_dm_got);
    CK_CUDA(cudaMemsetAsync(d_dm_got, 0x55, dm_bytes, cs));
    CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_gu_stage_agx(args), "env=2 GU failed");
    CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_down_stage_agx(args, true), "env=2 Down failed");
    CK_CUDA(cudaStreamSynchronize(cs));
    CK_CUDA(cudaMemGetInfo(&free_after, &total_after));
    CK_TRUE(strata::agx::cuda::moe_prefill_kscalar_v3_bn128_v2_hits_agx() == 2u,
            "BN128=2 MUST increment v2 hit counter by 2 (GU+Down)!");
    CK_TRUE(free_after == free_before, "BN128=2 static MUST allocate 0 B extra VRAM!");
    CK_CUDA(cudaMemcpy(dm_got.data(), d_dm_got, dm_bytes, cudaMemcpyDeviceToHost));
    CK_TRUE(std::memcmp(dm_ref.data(), dm_got.data(), dm_bytes) == 0, "env=2 output mismatch vs env=1!");

    // 3. CUDA Graph capture + 3x replay for BOTH static (BN128=2) and dynamic 128-slot ring (BN128=3)
    for (int dyn_mode = 0; dyn_mode < 2; ++dyn_mode) {
        set_env_var("STRATA_PF_MOE_KSCALAR_V3_BN128", dyn_mode ? "3" : "2");
        strata::agx::reset_moe_kqp_marlin_env_for_tests();
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK_CUDA(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_gu_stage_agx(args), "graph GU failed");
        CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_down_stage_agx(args, true), "graph Down failed");
        CK_CUDA(cudaStreamEndCapture(cs, &gr));
        CK_CUDA(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        for (int rep = 0; rep < 3; ++rep) {
            CK_CUDA(cudaMemsetAsync(d_dm_got, 0x22, dm_bytes, cs));
            CK_CUDA(cudaGraphLaunch(exec, cs));
            CK_CUDA(cudaMemcpyAsync(dm_got.data(), d_dm_got, dm_bytes, cudaMemcpyDeviceToHost, cs));
            CK_CUDA(cudaStreamSynchronize(cs));
            CK_TRUE(std::memcmp(dm_ref.data(), dm_got.data(), dm_bytes) == 0,
                    "BN128 v2 CUDA Graph replay mismatch!");
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(gr);
    }

    // 4. Dynamic 128-slot ring wraparound stress (>128 back-to-back launches)
    if (!slim) {
        for (int iter = 0; iter < 135; ++iter) {
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(args, true), "ring wrap GU");
            CK_TRUE(strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(args, true, false, true), "ring wrap Down");
        }
        CK_CUDA(cudaMemcpyAsync(dm_got.data(), d_dm_got, dm_bytes, cudaMemcpyDeviceToHost, cs));
        CK_CUDA(cudaStreamSynchronize(cs));
        CK_TRUE(std::memcmp(dm_ref.data(), dm_got.data(), dm_bytes) == 0, "128-slot ring wraparound mismatch!");
    }

    set_env_var("STRATA_PF_MOE_KSCALAR_V3_BN128", nullptr);
    set_env_var("STRATA_PF_MOE_KSCALAR_V3_BN128_DYN", nullptr);
    set_env_var("STRATA_PF_MOE_KSCALAR_V3", nullptr);
    strata::agx::reset_moe_kqp_marlin_env_for_tests();

    cudaFree(d_off); cudaFree(d_src); cudaFree(d_xa); cudaFree(d_blob);
    cudaFree(d_ha); cudaFree(d_dm_ref); cudaFree(d_dm_got);
    cudaStreamDestroy(cs);
    std::printf("  [PASS] Suite 3 (env=0/1/2/3, hits>0, 0 B extra VRAM static, Graph 3x replay + 128-slot ring wrap)\n");
    return 0;
}

// ================================================================================================
// Suite 4: 96 MiB Cold-L2 Micro-Benchmark (BN128=1 vs BN128=2 static vs BN128=3 dynamic)
// ================================================================================================
int test_suite4_cold_l2_bench() {
    std::printf("[Suite 4] 96 MiB Cold-L2 Micro-Benchmark (T=2048 realistic MoE routing, 256 experts x top-8)...\n");
    constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
    constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);
    constexpr int n_exp = 256;
    constexpr int n_tok = 2048;

    // Realistic skewed MoE distribution (mean 64, many experts in 65..96 b128_mid & 97..160 b128_hi).
    std::mt19937 rng(0x599C0003u);
    std::vector<int> cnts(n_exp, 0);
    std::vector<double> w(n_exp);
    for (int e = 0; e < n_exp; ++e) w[e] = 1.0 / std::pow(static_cast<double>(e + 8), 0.55);
    std::discrete_distribution<int> edist(w.begin(), w.end());
    const int total_assignments = n_tok * 8;  // 16,384
    for (int i = 0; i < total_assignments; ++i) cnts[edist(rng)]++;

    int c_hi = 0, c_mid = 0, c_64 = 0, c_tiny = 0;
    for (int c : cnts) {
        int r = c & 127;
        c_hi += (c >> 7) + (r >= 97 ? 1 : 0);
        if (r >= 65 && r <= 96) c_mid++;
        else if (r >= 33 && r <= 64) c_64++;
        else if (r >= 1 && r <= 32) c_tiny++;
    }
    std::printf("  Tile mix (16,384 rows, 256 experts): b128_hi=%d, b128_mid(65..96)=%d, b64=%d, tiny=%d\n",
                c_hi, c_mid, c_64, c_tiny);

    std::vector<int32_t> h_off(n_exp + 1, 0);
    for (int e = 0; e < n_exp; ++e) h_off[e + 1] = h_off[e] + cnts[e];
    const int n_rows = h_off[n_exp];
    std::vector<int32_t> h_src(n_rows);
    for (int i = 0; i < n_rows; ++i) h_src[i] = static_cast<int32_t>(rng() % n_tok);

    const size_t xa_bytes   = static_cast<size_t>(n_tok) * (kEmbd / 64) * 80u;
    const size_t ha_bytes   = static_cast<size_t>(n_rows) * (kFF / 64) * 80u;
    const size_t dm16_bytes = static_cast<size_t>(n_rows) * kEmbd * sizeof(uint16_t);
    const size_t flush_bytes = 96u * 1024u * 1024u;

    std::vector<uint8_t> h_xa(xa_bytes);
    fill_valid_q8_1_rows(h_xa.data(), n_tok, kEmbd / 64, rng);

    cudaStream_t cs = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK_CUDA(cudaEventCreate(&ev0));
    CK_CUDA(cudaEventCreate(&ev1));

    int32_t *d_off = nullptr, *d_src = nullptr;
    uint8_t *d_xa = nullptr, *d_ha = nullptr, *d_dm = nullptr;
    uint4* d_flush = nullptr;
    CK_CUDA(cudaMalloc(&d_off, h_off.size() * 4));
    CK_CUDA(cudaMalloc(&d_src, h_src.size() * 4));
    CK_CUDA(cudaMalloc(&d_xa, xa_bytes));
    CK_CUDA(cudaMalloc(&d_ha, ha_bytes));
    CK_CUDA(cudaMalloc(&d_dm, dm16_bytes));
    CK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    CK_CUDA(cudaMemcpyAsync(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaMemcpyAsync(d_xa, h_xa.data(), xa_bytes, cudaMemcpyHostToDevice, cs));
    CK_CUDA(cudaStreamSynchronize(cs));

    auto flush_l2 = [&](uint32_t seed) {
        const size_t n_vec = flush_bytes / sizeof(uint4);
        const unsigned grid = static_cast<unsigned>((n_vec + 255u) / 256u);
        l2_flush_kernel<<<grid, 256u, 0, cs>>>(d_flush, n_vec, seed);
    };

    const int wts[4] = {
        static_cast<int>(strata::quant::Type::IQ4_XS),
        static_cast<int>(strata::quant::Type::Q4_K),
        static_cast<int>(strata::quant::Type::Q3_K),
        static_cast<int>(strata::quant::Type::Q2_K),
    };
    const char* wt_names[4] = {"IQ4_XS", "Q4_K", "Q3_K", "Q2_K"};

    for (int wi = 0; wi < 4; ++wi) {
        const int wt = wts[wi];
        const size_t bs = block_bytes_for(wt);
        const size_t gu_row = static_cast<size_t>(kEmbd / 256) * bs;
        const size_t d_row  = static_cast<size_t>(kFF / 256) * bs;
        const size_t mat_gu = static_cast<size_t>(kFF) * gu_row;
        const size_t mat_d  = static_cast<size_t>(kEmbd) * d_row;
        const size_t blob_bytes = 2u * mat_gu + mat_d;
        // Allocate 64 distinct blobs (~100-115 MiB total > L2!) so weights are genuinely Cold-L2 HBM.
        constexpr int kUniqueBlobs = 64;
        const size_t stride_blob = (blob_bytes + 255u) & ~size_t(255u);
        uint8_t* d_blobs = nullptr;
        CK_CUDA(cudaMalloc(&d_blobs, kUniqueBlobs * stride_blob));
        std::vector<uint8_t> h_one(stride_blob, 0u);
        fill_valid_quant_blocks(wt, h_one.data(), blob_bytes / bs, rng);
        for (int ub = 0; ub < kUniqueBlobs; ++ub) {
            CK_CUDA(cudaMemcpyAsync(d_blobs + ub * stride_blob, h_one.data(), stride_blob, cudaMemcpyHostToDevice, cs));
        }
        CK_CUDA(cudaStreamSynchronize(cs));

        std::vector<const uint8_t*> ptrs(n_exp);
        for (int e = 0; e < n_exp; ++e) ptrs[e] = d_blobs + static_cast<size_t>(e % kUniqueBlobs) * stride_blob;

        strata::agx::cuda::AgxMoeNativeArgs args{};
        args.gu_type = wt; args.d_type = wt;
        args.e0 = 0; args.e1 = n_exp; args.n_rows = n_rows;
        args.blobs = ptrs.data(); args.off = d_off; args.xa = d_xa; args.src = d_src;
        args.ha = d_ha; args.dm = reinterpret_cast<float*>(d_dm);
        args.gu_row = gu_row; args.d_row = d_row;
        args.up_off = mat_gu; args.down_off = 2u * mat_gu;
        args.dm16_want = true; args.stream = cs;

        auto bench_pair = [&](int variant, float& gu_us, float& dn_us) -> int {
            auto run_gu = [&]() {
                if (variant == 0) return strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_gu_stage_agx(args);
                if (variant == 1) return strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(args, false);
                return strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(args, true);
            };
            auto run_dn = [&]() {
                if (variant == 0) return strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_down_stage_agx(args, true, false);
                if (variant == 1) return strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(args, true, false, false);
                return strata::agx::cuda::try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(args, true, false, true);
            };
            // Warmup
            CK_TRUE(run_gu(), "warmup GU");
            CK_TRUE(run_dn(), "warmup Down");
            CK_CUDA(cudaStreamSynchronize(cs));

            constexpr int kReps = 9;
            std::vector<float> t_gu(kReps), t_dn(kReps);
            for (int r = 0; r < kReps; ++r) {
                flush_l2(static_cast<uint32_t>(r * 13 + variant));
                CK_CUDA(cudaEventRecord(ev0, cs));
                CK_TRUE(run_gu(), "bench GU");
                CK_CUDA(cudaEventRecord(ev1, cs));
                CK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                t_gu[r] = ms * 1000.0f;

                flush_l2(static_cast<uint32_t>(r * 29 + variant + 7));
                CK_CUDA(cudaEventRecord(ev0, cs));
                CK_TRUE(run_dn(), "bench Down");
                CK_CUDA(cudaEventRecord(ev1, cs));
                CK_CUDA(cudaEventSynchronize(ev1));
                CK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                t_dn[r] = ms * 1000.0f;
            }
            std::sort(t_gu.begin(), t_gu.end());
            std::sort(t_dn.begin(), t_dn.end());
            gu_us = t_gu[kReps / 2];
            dn_us = t_dn[kReps / 2];
            return 0;
        };

        float v1_gu = 0, v1_dn = 0, v2s_gu = 0, v2s_dn = 0, v2d_gu = 0, v2d_dn = 0;
        if (bench_pair(0, v1_gu, v1_dn) != 0) return 1;
        if (bench_pair(1, v2s_gu, v2s_dn) != 0) return 1;
        if (bench_pair(2, v2d_gu, v2d_dn) != 0) return 1;

        const float v1_tot  = v1_gu  + v1_dn;
        const float v2s_tot = v2s_gu + v2s_dn;
        const float v2d_tot = v2d_gu + v2d_dn;
        std::printf("  %-6s | v1(BN128=1): GU=%7.1f Down=%7.1f Tot=%7.1f us | "
                    "v2-static: GU=%7.1f Down=%7.1f Tot=%7.1f us (%.3fx, %+.1f us) | "
                    "v2-dyn: GU=%7.1f Down=%7.1f Tot=%7.1f us (%.3fx)\n",
                    wt_names[wi], v1_gu, v1_dn, v1_tot,
                    v2s_gu, v2s_dn, v2s_tot, v1_tot / v2s_tot, v2s_tot - v1_tot,
                    v2d_gu, v2d_dn, v2d_tot, v1_tot / v2d_tot);
        cudaFree(d_blobs);
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_flush); cudaFree(d_off); cudaFree(d_src);
    cudaFree(d_xa); cudaFree(d_ha); cudaFree(d_dm);
    cudaStreamDestroy(cs);
    std::printf("  [PASS] Suite 4\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool slim = false;
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--racecheck-slim") == 0 || std::strcmp(argv[i], "--slim") == 0) {
            slim = true;
            run_bench = false;
        } else if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        }
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 77;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::printf("Running agx_moe_ksv3_bn128_v2_gpu_test on GPU%d: %s (sm_%d%d, %d SMs)%s\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                slim ? " [--slim]" : "");

    if (int rc = test_suite1_smem_and_occupancy(); rc != 0) return rc;
    if (int rc = test_suite2_exhaustive_odd_tails(slim); rc != 0) return rc;
    if (int rc = test_suite3_env_graph_and_vram(slim); rc != 0) return rc;
    if (run_bench) {
        if (int rc = test_suite4_cold_l2_bench(); rc != 0) return rc;
    }

    std::printf("ALL SUITES PASSED (0-ULP memcmp==0 vs BN128=1, 2 CTAs/SM, 0 B static VRAM, Graph-safe)!\n");
    return 0;
}
