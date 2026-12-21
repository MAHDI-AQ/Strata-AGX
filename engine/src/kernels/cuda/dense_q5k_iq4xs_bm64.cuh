// src/kernels/cuda/dense_q5k_iq4xs_bm64.cuh - Double-buffered BM=64 cp.async.cg Q5_K & IQ4_XS INT8 TC decode kernels (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included inside namespace strata::kernels in dense_i8_tc.cu under #ifdef STRATA_Q4_OPT.
// Extends the STRATA_Q6K_BM64_DEC / STRATA_Q8_BM64_DEC 2x-4x occupancy BM=64 cp.async.cg decode path
// to Q5_K (176 B = 11 x 16 B exact) and IQ4_XS (136 B = 8.5 x 16 B in 9 x 16 B = 144 B slabs) under
// STRATA_QWEN4_DEC_BM64_EXT=1 (default 0):
//   - Q5_K  t8  (DB=true): 2*64*176 + 2560 = 25,088 B SMEM (MW=4 x KW=2, <= 32 KiB, 0 spills sm_86/sm_89)
//   - Q5_K  t16 (DB=true): 2*64*176 + 5120 = 27,648 B SMEM (MW=4 x TW=2, 0 KW red, 0 spills sm_86/sm_89)
//   - IQ4XS t8  (DB=true): 2*64*144 + 2176 = 20,608 B SMEM (MW=4 x KW=2, <= 32 KiB, 0 spills sm_86/sm_89)
//   - IQ4XS t16 (DB=true): 2*64*144 + 4352 = 22,784 B SMEM (MW=4 x TW=2, 0 KW red, 0 spills sm_86/sm_89)
#pragma once

#ifdef STRATA_Q4_OPT

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// Stage BN*8 Q81Blocks (K=256 chunk) from L2-resident xq into compact s_xq + s_dx + s_xs (for Q5_K min terms).
template <int BN>
__device__ __forceinline__ void load_q81_chunk_to_smem_xs(
    const Q81Block* __restrict__ xq, int8_t* s_xq, float* s_dx, float* s_xs,
    int T, int nb32, int k_blk0, int tid) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        uint4* d4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
        if (tk < T) {
            const Q81Block& blk = xq[(size_t) tk * (size_t) nb32 + (size_t) (k_blk0 + b)];
            const float dx = __low2float(blk.ds);
            s_dx[idx] = dx;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
            const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
            int qsum = __dp4a(0x01010101, (int) x0, 0);
            qsum = __dp4a(0x01010101, (int) x1, qsum);
            qsum = __dp4a(0x01010101, (int) x2, qsum);
            qsum = __dp4a(0x01010101, (int) x3, qsum);
            qsum = __dp4a(0x01010101, (int) x4, qsum);
            qsum = __dp4a(0x01010101, (int) x5, qsum);
            qsum = __dp4a(0x01010101, (int) x6, qsum);
            qsum = __dp4a(0x01010101, (int) x7, qsum);
            s_xs[idx] = dx * (float) qsum;
            d4[0] = make_uint4(x0, x1, x2, x3);
            d4[1] = make_uint4(x4, x5, x6, x7);
        } else {
            s_dx[idx] = 0.0f;
            s_xs[idx] = 0.0f;
            d4[0] = make_uint4(0u, 0u, 0u, 0u);
            d4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Evaluate Q5_K superblock rows (blk0, blk1) across pair index j in [j_lo .. j_hi) (each j covers sub-blocks 2*j, 2*j+1).
__device__ __forceinline__ void eval_q5k_smem_jrange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const float* s_dx, const float* s_xs,
    int tok_base, int j_lo, int j_hi, int g, int tig, float (&acc)[4]) {
    const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
    const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
    const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
    const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
    const uint8_t* sc0_p = blk0 + 4;
    const uint8_t* sc1_p = blk1 + 4;
    const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
    const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
    const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
    const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
    const uint8_t* qs0_p = blk0 + 48;
    const uint8_t* qs1_p = blk1 + 48;
    const int tg = tok_base + g;
    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll 1
    for (int j = j_lo; j < j_hi; ++j) {
        const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
        const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
        const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;

#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int b = 2 * j + hi;
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
            if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
            const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
            const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

            const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

            const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
            const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
            const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
            const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

            acc[0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[0]));
            acc[1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[1]));
            acc[2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[2]));
            acc[3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[3]));
        }
    }
}

// Evaluate IQ4_XS superblock rows (blk0, blk1; 8B-aligned in SMEM) across sub-blocks b in [b_lo .. b_hi).
__device__ __forceinline__ void eval_iq4xs_smem_brange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx,
    int tok_base, int b_lo, int b_hi, int g, int tig, float (&acc)[4]) {
    const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
    const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
    const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
    const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
    const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
    const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;
    const int tg = tok_base + g;
    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll 1
    for (int b = b_lo; b < b_hi; ++b) {
        const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
        const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
        const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
        const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;

        const uint32_t raw0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4) : 0u;
        const uint32_t raw1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4) : 0u;
        const uint2 w0_lh = iq4nl_lut8(raw0);
        const uint2 w1_lh = iq4nl_lut8(raw1);

        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
        int32_t d[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);

        const float dx0 = __half2float(s_dx[t0 * 8 + b]);
        const float dx1 = __half2float(s_dx[t1 * 8 + b]);
        acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
        acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
        acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
    }
}

#endif  // !__HIPCC__ && __CUDA_ARCH__ >= 800

// ---- BM=64 BN=8 cp.async.cg Q5_K Decode Kernel (T=1..8, N >= 8192, 256 threads) ----
template <bool DB>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q5k_bm64_t8_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 8;
    constexpr int NBUF = DB ? 2 : 1;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tiles 0, 16, 32, 48)
    const int kw = warp & 1;       // 0..1 (j=0..1 or j=2..3)

    const int m0 = (int) blockIdx.x * BM;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 176u;

    __shared__ alignas(16) uint8_t sw[NBUF][BM][176];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
            float xs[BN * 8];
        } x;
        float red[BM][BN];
    } u;

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..10 active (11 * 16 = 176 B)

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 11) {
            const size_t coff = (size_t) chunk * 176u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                const bool ok = row < n_out;
                const uint8_t* src = weights + (size_t) (ok ? row : 0) * rbytes + coff + (size_t) w_seg * 16u;
                const int z = ok ? 16 : 0;
                const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(z) : "memory");
            }
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (DB) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = DB ? (chunk & 1) : 0;
        if constexpr (!DB) {
            stage_w(chunk, 0);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        load_q81_chunk_to_smem_xs<BN>(xq, u.x.xq, u.x.dx, u.x.xs, T, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if constexpr (DB) {
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        if (m0 + mw * 16 < n_out) {
            eval_q5k_smem_jrange(
                sw[cur][lr0], sw[cur][lr1], v0, v1,
                u.x.xq, u.x.dx, u.x.xs, 0, kw * 2, kw * 2 + 2, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    if (kw == 1) {
        u.red[lr0][t0] = acc[0];
        u.red[lr0][t1] = acc[1];
        u.red[lr1][t0] = acc[2];
        u.red[lr1][t1] = acc[3];
    }
    __syncthreads();
    if (kw == 0) {
        if (v0) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[0] + u.red[lr0][t0];
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r0] = acc[1] + u.red[lr0][t1];
        }
        if (v1) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[2] + u.red[lr1][t0];
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r1] = acc[3] + u.red[lr1][t1];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- BM=64 BN=16 cp.async.cg Q5_K Decode Kernel (T=9..16, N >= 8192, 256 threads, zero KW reduction) ----
template <bool DB>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q5k_bm64_t16_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;
    constexpr int NBUF = DB ? 2 : 1;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tiles 0, 16, 32, 48)
    const int tw = warp & 1;       // 0..1 (tok tiles 0, 8)
    const int tok_base = tw * 8;

    const int m0 = (int) blockIdx.x * BM;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 176u;

    __shared__ alignas(16) uint8_t sw[NBUF][BM][176];
    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[BN * 8];

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 11) {
            const size_t coff = (size_t) chunk * 176u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                const bool ok = row < n_out;
                const uint8_t* src = weights + (size_t) (ok ? row : 0) * rbytes + coff + (size_t) w_seg * 16u;
                const int z = ok ? 16 : 0;
                const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(z) : "memory");
            }
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (DB) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = DB ? (chunk & 1) : 0;
        if constexpr (!DB) {
            stage_w(chunk, 0);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        load_q81_chunk_to_smem_xs<BN>(xq, s_xq, s_dx, s_xs, T, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if constexpr (DB) {
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        if ((m0 + mw * 16 < n_out) && (tok_base < T)) {
            eval_q5k_smem_jrange(
                sw[cur][lr0], sw[cur][lr1], v0, v1,
                s_xq, s_dx, s_xs, tok_base, 0, 4, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;
    if (v0) {
        if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[0];
        if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r0] = acc[1];
    }
    if (v1) {
        if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[2];
        if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r1] = acc[3];
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- BM=64 BN=8 cp.async.cg IQ4_XS Decode Kernel (T=1..8, N >= 8192, 256 threads) ----
template <bool DB>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_iq4xs_bm64_t8_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 8;
    constexpr int NBUF = DB ? 2 : 1;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tiles 0, 16, 32, 48)
    const int kw = warp & 1;       // 0..1 (b=0..3 or b=4..7)

    const int m0 = (int) blockIdx.x * BM;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 136u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[NBUF][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            __half dx[BN * 8];
        } x;
        float red[BM][BN];
    } u;

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..8 active (9 * 16 = 144 B)
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 9) {
            const size_t coff = (size_t) chunk * 136u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                const bool row_ok = row < n_out;
                const uintptr_t raw = w_lo + (size_t) (row_ok ? row : 0) * rbytes + coff;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(z) : "memory");
            }
        }
    };

    const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
    const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (DB) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = DB ? (chunk & 1) : 0;
        if constexpr (!DB) {
            stage_w(chunk, 0);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        load_q81_chunk_to_smem<BN>(xq, u.x.xq, u.x.dx, 0, T, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (__builtin_expect(tile_has_edge && (w_seg < 9) && (chunk == 0 || chunk == chunks - 1), 0)) {
            const size_t coff = (size_t) chunk * 136u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                if (row < n_out) {
                    const uintptr_t raw = w_lo + (size_t) row * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = addr > raw ? addr : raw;
                        const uintptr_t hi = (addr + 16u) < (raw + 136u) ? (addr + 16u) : (raw + 136u);
                        for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                            sw[cur][lr][(int) (ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (DB) {
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        if (m0 + mw * 16 < n_out) {
            const int c8 = (chunk & 1) << 3;
            eval_iq4xs_smem_brange(
                &sw[cur][lr0][(off0_base + c8) & 15],
                &sw[cur][lr1][(off1_base + c8) & 15],
                v0, v1, u.x.xq, u.x.dx, 0, kw * 4, kw * 4 + 4, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    if (kw == 1) {
        u.red[lr0][t0] = acc[0];
        u.red[lr0][t1] = acc[1];
        u.red[lr1][t0] = acc[2];
        u.red[lr1][t1] = acc[3];
    }
    __syncthreads();
    if (kw == 0) {
        if (v0) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[0] + u.red[lr0][t0];
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r0] = acc[1] + u.red[lr0][t1];
        }
        if (v1) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[2] + u.red[lr1][t0];
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r1] = acc[3] + u.red[lr1][t1];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- BM=64 BN=16 cp.async.cg IQ4_XS Decode Kernel (T=9..16, N >= 8192, 256 threads, zero KW reduction) ----
template <bool DB>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_iq4xs_bm64_t16_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;
    constexpr int NBUF = DB ? 2 : 1;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tiles 0, 16, 32, 48)
    const int tw = warp & 1;       // 0..1 (tok tiles 0, 8)
    const int tok_base = tw * 8;

    const int m0 = (int) blockIdx.x * BM;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 136u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[NBUF][BM][144];
    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ __half s_dx[BN * 8];

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 9) {
            const size_t coff = (size_t) chunk * 136u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                const bool row_ok = row < n_out;
                const uintptr_t raw = w_lo + (size_t) (row_ok ? row : 0) * rbytes + coff;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(z) : "memory");
            }
        }
    };

    const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
    const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (DB) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = DB ? (chunk & 1) : 0;
        if constexpr (!DB) {
            stage_w(chunk, 0);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        load_q81_chunk_to_smem<BN>(xq, s_xq, s_dx, 0, T, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (__builtin_expect(tile_has_edge && (w_seg < 9) && (chunk == 0 || chunk == chunks - 1), 0)) {
            const size_t coff = (size_t) chunk * 136u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                if (row < n_out) {
                    const uintptr_t raw = w_lo + (size_t) row * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = addr > raw ? addr : raw;
                        const uintptr_t hi = (addr + 16u) < (raw + 136u) ? (addr + 16u) : (raw + 136u);
                        for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                            sw[cur][lr][(int) (ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (DB) {
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        if ((m0 + mw * 16 < n_out) && (tok_base < T)) {
            const int c8 = (chunk & 1) << 3;
            eval_iq4xs_smem_brange(
                &sw[cur][lr0][(off0_base + c8) & 15],
                &sw[cur][lr1][(off1_base + c8) & 15],
                v0, v1, s_xq, s_dx, tok_base, 0, 8, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;
    if (v0) {
        if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[0];
        if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r0] = acc[1];
    }
    if (v1) {
        if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[2];
        if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r1] = acc[3];
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static bool dense_i8_tc_q5k_iq4xs_bm64_cpasync_ok() {
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        cudaFuncAttributes fa0{}, fa1{}, fa2{}, fa3{};
        const bool ok =
            cudaFuncGetAttributes(&fa0, dense_i8_tc_q5k_bm64_t8_cpasync_kernel<true>) == cudaSuccess &&
            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa1, dense_i8_tc_q5k_bm64_t16_cpasync_kernel<true>) == cudaSuccess &&
            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa2, dense_i8_tc_iq4xs_bm64_t8_cpasync_kernel<true>) == cudaSuccess &&
            fa2.binaryVersion >= 80 && fa2.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa3, dense_i8_tc_iq4xs_bm64_t16_cpasync_kernel<true>) == cudaSuccess &&
            fa3.binaryVersion >= 80 && fa3.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
#else
    return false;
#endif
}

#endif  // STRATA_Q4_OPT
