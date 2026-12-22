// src/agx/cuda/qsa_prompt_attn_agx.cu - Strata-AGX Q4_0 QSA Prompt Attention sidecar (-rdc=false).
//
// Ports opt-in AGX Q4_0 prompt attention paths from main (977aa8f6c):
//   - STRATA_PROMPT_ATTN_Q4_IMMA (prompt_attn_q4v3_kernel)
//   - STRATA_QWEN4_PA_FP16_TC / STRATA_QWEN4_PA_F16TC_FAST / STRATA_QWEN4_PA_FP16_TC_MIN_NQ
//   - STRATA_QSA_PROMPT_ATTN_POW2 / STRATA_QSA_PROMPT_ATTN_SHARED_KV
//   - STRATA_QWEN4_QSA_PA_IMMA (Q4-IMMA-v4 split3)
//   - STRATA_PROMPT_ATTN_SPLIT_KV
//   - Optional fused FWHT256 + gate epilogue (rot_out)
//
// Cleanly coexists with upstream v0.2.37 PA_I8_TR: every hook dispatcher returns false
// immediately unless an AGX prompt-attn flag is explicitly enabled.
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_qsa_agx.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/core/cuda_capture_guard.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int CH2 = 32;

__device__ __forceinline__ int swz(int cell, int byte) {
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem; (void) gmem; (void) valid;
    __trap();
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
[[maybe_unused]] __device__ __forceinline__ uint32_t swz_p2t(int row, int c16) {
    return (uint32_t) ((row << 6) | (((c16 ^ ((row >> 1) & 3) ^ ((row >> 3) & 1)) & 3) << 4));
}

int g_pa_q4_imma = -1;

inline int agx_pa_split_kv_min_blocks() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PROMPT_ATTN_SPLIT_KV");
        if (!e || !*e) return 0;
        const int parsed = std::atoi(e);
        if (parsed <= 0) return 0;
        return parsed == 1 ? 64 : parsed;
    }();
    return v;
}

inline bool agx_pa_q4_imma_on() {
    if (g_pa_q4_imma >= 0) return g_pa_q4_imma != 0;
    return strata::agx::decode_env::prompt_attn_q4_imma();
}

inline bool agx_pa_any_flag_on() {
    return agx_pa_q4_imma_on() ||
           strata::agx::decode_env::pa_fp16_tc() ||
           strata::agx::decode_env::pa_f16tc_fast() ||
           strata::agx::decode_env::prompt_attn_split_kv() ||
           strata::agx::decode_env::qsa_prompt_attn_pow2() ||
           strata::agx::decode_env::qsa_prompt_attn_shared_kv() ||
           strata::agx::decode_env::qsa_pa_imma();
}


constexpr int HD = 256;           // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next); the tiles pad the rows to 16, so G <= 16
static_assert(G >= 1 && G <= 16, "qsa_prompt_attn: query heads per KV head must be 1..16 (one M16 tile)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_prompt_attn is compiled for core/geometry.hpp");
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// The MMA below needs sm_75 or newer (Turing runs it as two k=8 steps); cp.async needs sm_80. Builds for pre-sm_75
// cards compile the MMA to a trap; qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs
// there.  Turing compiles cp_async16 to a trap as well and takes the v1 kernel instead of launch_i8.
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the old kernel (below)
#define STRATA_PA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_PA_SM80 1
#else
#define STRATA_PA_SM80 0
#endif

// m16n8k16 with f16 inputs needs sm_80.  Turing (sm_75) has m16n8k8 with the SAME A/B/C register mapping, so the
// k=16 step is two k=8 steps on the fragments as they are already laid out: a[0]/a[1] are rows gid/gid+8 at k columns
// 2*tig..2*tig+1 (b[0]'s k rows), a[2]/a[3] the same rows at k columns 2*tig+8..2*tig+9 (b[1]'s k rows).  The
// products then add into the same FP32 C registers in the order hi-part-0, hi-part-1, which is the order the k16
// instruction accumulates in as well - but the sum now rounds twice, so the two paths do not agree bit for bit.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80 && (defined(__HIPCC__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750)
    __trap();   // AMD and pre-Turing builds: no mma.sync (the host keeps the old kernel there)
#elif !STRATA_PA_SM80
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
// KV_MODE 4 (Q4_0 K and V, `--kv q4_0`): mode 1 with a scale per 32 values - each q4_0 block's codes enter as exact
// int8 (code - 8) and its fp16 scale is applied in FP32, as mode 1's are; the caller rotates q and un-rotates the
// output (kv_q4.hpp).
// KV_MODE 5 (`--kv fp8`, kv_fp8.hpp; lane Q4-KV): mode 0's shared-memory layout (fp16 K and V rows, scales 1) filled at the gather
// from E4M3 bytes x the group's fp16 scale; everything after the gather is mode 0's.
__device__ __forceinline__ uint4 fp8_piece_h8(const int8_t* codes, const uint16_t* scale, long long r, int pc) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(codes + r * HD) + pc);
    const float sc = __half2float(__ushort_as_half(__ldg(scale + r * (HD / KV_Q8_GROUP) + (pc * 8) / KV_Q8_GROUP)));
    const uint8_t* c = reinterpret_cast<const uint8_t*>(&raw);
    uint4 o;
    __half2* h = reinterpret_cast<__half2*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(kv_fp8_to_f32(c[2 * j]) * sc, kv_fp8_to_f32(c[2 * j + 1]) * sc);
    return o;
}

template <int KV_MODE, bool PF = false>
struct Smem {
    using KElem = typename std::conditional<KV_MODE == 0 || KV_MODE == 5, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1 || KV_MODE == 4, int8_t, __half>::type;
    static constexpr int KROW = (KV_MODE == 0 || KV_MODE == 5) ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = (KV_MODE == 1 || KV_MODE == 4) ? HD + 16 : HD + 8;
    static constexpr int NG = KV_MODE == 4 ? HD / QK4_0 : 4;      // scale groups per row (q4_0: 8 of 32, else 4 of 64)
    __half qh[16][QS];
    __half ql[16][QS];
    // int8 K/V (mode 1): K is read only by the scores and V only by p.v, so they share one buffer - V is stored over K
    // after the scores (prompt_attn_kernel).  37.9 -> 29.2 KB: two blocks fit an SM's 64 KB on Turing instead of one.
    struct Rows { KElem k[CH][KROW]; VElem v[CH][VROW]; };
    struct SharedRows { union { KElem k[CH][KROW]; VElem v[CH][VROW]; }; };
    typename std::conditional<(KV_MODE == 1 || KV_MODE == 4) && PF, SharedRows, Rows>::type kv;
    float ks[CH][NG];
    float vs[CH][NG];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};

template <int KV_MODE, bool PF = false, bool GATE = false, bool ROT_OUT = false>
__global__ void __launch_bounds__(THREADS) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_kv_heads,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap, const float* __restrict__ qf = nullptr,
                                                              uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE, PF>& S = *reinterpret_cast<Smem<KV_MODE, PF>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // int8 K/V: the next chunk's rows are loaded into registers while this chunk computes (Turing has no cp.async, and
    // at 1 block per SM the gather's latency was the kernel's largest stall), then stored to shared memory exactly as
    // the gather below stores them: the same bytes in the same places, the same arithmetic after.
    constexpr bool PREFETCH = KV_MODE == 1 && PF;
    constexpr int KP = HD / 16;                               // 16-byte pieces per int8 row
    constexpr int PPT = PREFETCH ? CH * KP / THREADS : 1;     // pieces per thread
    static_assert(!PREFETCH || (CH * KP) % THREADS == 0 && CH * 4 == THREADS, "prefetch layout");
    uint4 pk[PPT], pv[PPT];
    float pa = 0.0f, pb = 0.0f;
    auto row_of = [&](int c0, int c) -> long long {          // as S.row below; -1 past the chunk's cells
        if (c >= min(CH, n - c0)) return -1;
        const int cell = ids[c0 + c];
        if (cell < 0) return -1;
        const long long page = (long long) p.page_table[cell / page_size];
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto fetch = [&](int c0) {
        if constexpr (PREFETCH) {
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                const long long r = row_of(c0, c);
                pk[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
                pv[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
            }
            const int c = t / 4, g = t % 4;
            const long long r = row_of(c0, c);
            pa = r >= 0 ? __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
            pb = r >= 0 ? __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
        }
    };
    if constexpr (PREFETCH) fetch(0);

    // q4_0 row -> exact int8 codes + FP32 scale. Both gathers call this with the same item order and math.
    auto q4_gather = [&](int c, int b, const uint8_t* base, int8_t* dst, float* scale) {
        constexpr int BLKS = HD / QK4_0;
        constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
        const long long r = S.row[c];
        uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
        float d = 0.0f;
        if (r >= 0) {
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(base + r * BYTES) + b;
            d = __half2float(__ushort_as_half(__ldg(&blk->d)));
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
            uint32_t w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                w[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
            // per byte: the low nibble minus 8 is element j, the high one minus 8 element j + 16
            lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
            hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        }
        reinterpret_cast<uint4*>(dst)[0] = lo;
        reinterpret_cast<uint4*>(dst)[1] = hi;
        *scale = d;
    };

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if constexpr (PREFETCH) {
            __syncthreads();   // the previous chunk's p.v is done with k, v, s
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = pk[j];
            }
            S.ks[t / 4][t % 4] = pa;
            S.vs[t / 4][t % 4] = pb;
            __syncthreads();
        } else {
        if (t < CH) {
            long long r = -1;
            if (t < nh) {
                const int cell = ids[c0 + t];
                if (cell >= 0) {
                    const long long page = (long long) p.page_table[cell / page_size];
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            S.row[t] = r;
        }
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v, s
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        if constexpr (KV_MODE == 4) {
            // q4_0 K and V: one (K or V, cell, block) per item - the block's 16 code bytes (2-byte aligned: eight
            // 16-bit loads) become 32 exact int8 codes (element j in the low nibble of byte j, j + 16 in the high
            // one), its fp16 scale goes to ks/vs
            constexpr int BLKS = HD / QK4_0;
            if constexpr (PF) {
                // shared K/V: only K is needed until the scores are done
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    q4_gather(c, b, p.k_q4, &S.kv.k[c][b * QK4_0], &S.ks[c][b]);
                }
            } else {
                for (int i = t; i < 2 * CH * BLKS; i += THREADS) {
                    const int kv = i / (CH * BLKS), rem = i % (CH * BLKS), c = rem / BLKS, b = rem % BLKS;
                    q4_gather(c, b, kv == 0 ? p.k_q4 : p.v_q4,
                              kv == 0 ? &S.kv.k[c][b * QK4_0] : &S.kv.v[c][b * QK4_0],
                              kv == 0 ? &S.ks[c][b] : &S.vs[c][b]);
                }
            }
        } else {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + pc);
                    else if constexpr (KV_MODE == 5)
                        kx = fp8_piece_h8(p.k_q, p.k_scale, r, pc);
                    else   // modes 1 and 3: the K side is INT8
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = kx;
            }
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.kv.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.kv.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.kv.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                for (int i = t; i < CH * VPIECES; i += THREADS) {
                    const int c = i / VPIECES, pc = i % VPIECES;
                    const long long r = S.row[c];
                    uint4 vx = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc);
                        else if constexpr (KV_MODE == 5)
                            vx = fp8_piece_h8(p.v_q, p.v_scale, r, pc);
                        else
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + pc);
                    }
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = vx;
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        }
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per scale group (64 dims; q4_0's 32)
        constexpr int NG = Smem<KV_MODE>::NG, KPG = HD / 16 / NG;   // groups per row, 16-dim MMA steps per group
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE != 0 && KV_MODE != 5) {   // modes 1 and 3: the K side is INT8 codes
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        if constexpr (PREFETCH) {   // the scores are done with K: V goes over it (read after the softmax's barrier)
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = pv[j];
            }
            if (c0 + CH < n) fetch(c0 + CH);   // the next chunk's rows, in flight while this one finishes
        }
        if constexpr (PF && KV_MODE == 4) {   // the scores are done with K: V goes over it before p.v
            constexpr int BLKS = HD / QK4_0;
            for (int i = t; i < CH * BLKS; i += THREADS) {
                const int c = i / BLKS, b = i % BLKS;
                q4_gather(c, b, p.v_q4, &S.kv.v[c][b * QK4_0], &S.vs[c][b]);
            }
        }
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[r][sub * PER + j]; mx = fmaxf(mx, x[j]); }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w (q4_0: groups 2w and 2w+1, four n-tiles
        // each). A group's scale is folded into p relative to the chunk's largest magnitude (q4_0's scales are signed:
        // the reference d = max / -8), times 2^14 (|p'| <= 2^14: inside FP16's range, its lo half out of the subnormals); the
        // chunk's sum is then added to the running one in FP32 with the factor taken back out
        {
            constexpr int GPW = NG / 4, JPG = 8 / GPW;   // scale groups per warp, n-tiles per group
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
            const int vg = warp * GPW + gi;
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            vdown_g[gi] = vmax * (1.0f / 16384.0f);
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][vg] * vup, w1 = S.vs[cA + 1][vg] * vup, w2 = S.vs[cB][vg] * vup,
                            w3 = S.vs[cB + 1][vg] * vup;
                const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int jj = 0; jj < JPG; ++jj) {
                    const int j = gi * JPG + jj;
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 1 || KV_MODE == 4) {
                        const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.kv.v[cA][d], S.kv.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.kv.v[cB][d], S.kv.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    if constexpr (GATE) {
        auto hf_bits = [](float f) __attribute__((always_inline)) -> uint16_t {
            return __half_as_ushort(__float2half_rn(f));
        };
        const float* qf_q = qf + (size_t) qi * (size_t) n_head * 2 * HD + (size_t) kvh * G * 2 * HD;
        uint16_t* o_q = o16 + (size_t) qi * (size_t) ld16 + (size_t) kvh * G * HD;
        if constexpr (ROT_OUT) {
            static_assert(sizeof(Smem<KV_MODE, PF>) >= (size_t) G * HD * sizeof(float), "Smem fits rotated epilogue");
            float (*sm_out)[HD] = reinterpret_cast<float (*)[HD]>(smem_raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&sm_out[gid][d]) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
                if (gid + 8 < G)
                    *reinterpret_cast<float2*>(&sm_out[gid + 8][d]) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
            }
            __syncthreads();
            for (int h = warp; h < G; h += 4) {
                float reg[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) reg[i] = sm_out[h][i * 32 + lane] * (1.0f / 16.0f);
#pragma unroll
                for (int b = 1; b < 32; b <<= 1) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float v = reg[j], v2 = __shfl_xor_sync(0xffffffffu, v, b, 32);
                        reg[j] = (lane & b) == 0 ? v + v2 : v2 - v;
                    }
                }
#pragma unroll
                for (int b = 32; b < 256; b <<= 1) {
                    const int stp = b / 32;
#pragma unroll
                    for (int j = 0; j < 8; j += 2 * stp) {
#pragma unroll
                        for (int k = 0; k < stp; ++k) {
                            const float x = reg[j + k], y = reg[j + k + stp];
                            reg[j + k] = x + y;
                            reg[j + k + stp] = x - y;
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = i * 32 + lane;
                    const float g = qf_q[(size_t) h * 2 * HD + HD + d];
                    o_q[(size_t) h * HD + d] = hf_bits(reg[i] * (1.0f / (1.0f + expf(-g))));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                const float2 g0 = *reinterpret_cast<const float2*>(qf_q + (size_t) gid * 2 * HD + HD + d);
                const float x00 = (acc[j][0] * i0) * (1.0f / (1.0f + expf(-g0.x)));
                const float x01 = (acc[j][1] * i0) * (1.0f / (1.0f + expf(-g0.y)));
                *reinterpret_cast<uint32_t*>(o_q + (size_t) gid * HD + d) =
                    (uint32_t) hf_bits(x00) | ((uint32_t) hf_bits(x01) << 16);
                if (gid + 8 < G) {
                    const float2 g1 = *reinterpret_cast<const float2*>(qf_q + (size_t) (gid + 8) * 2 * HD + HD + d);
                    const float x10 = (acc[j][2] * i1) * (1.0f / (1.0f + expf(-g1.x)));
                    const float x11 = (acc[j][3] * i1) * (1.0f / (1.0f + expf(-g1.y)));
                    *reinterpret_cast<uint32_t*>(o_q + (size_t) (gid + 8) * HD + d) =
                        (uint32_t) hf_bits(x10) | ((uint32_t) hf_bits(x11) << 16);
                }
            }
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}


// ---- v3 (int8 KV, opt-in STRATA_PROMPT_ATTN_IMMA=1): v2's block, pipeline and online softmax, with both products on
// INT8 tensor cores (mma m16n8k32 s8, int32 accumulation).  K and V enter as the int8 codes they are - no int8 -> fp16
// conversion - and the other operand as THREE 8-bit parts: q per (head, 64-dim group) and p * v_scale per (head, chunk)
// scaled to 127, then X = rint(x * 65536) split exactly into h (signed), l (signed) and m (unsigned) bytes - 24 bits,
// as fine as FP32 itself and finer than the FP16 hi + lo split v2 uses (~22 bits).  Each part's int32 sum is exact; the three meet in
// FP32 as h + (l * 256 + m) / 65536 (m unsigned: a u8 x s8 MMA).  INT8 MMA runs ~3.1x FP16's rate on sm_120 (732 vs 233 measured), so three INT8
// MMAs cost about one FP16 MMA where v2 spends two.  p.v takes each thread's 8 consecutive dims across the 8 n-tiles
// (n-tile j, column n = dim n * 8 + j), so a thread reads 8 bytes of a V row per cell and byte-transposes 4 cells.
__device__ __forceinline__ void imma16832(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// the low part's MMA: unsigned A (m in 0..255), signed B
__device__ __forceinline__ void imma16832_us(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// signed A (s8), unsigned B (m in 0..255) for transposed 3-pass Q.K
__device__ __forceinline__ void imma16832_su(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// x (|x| <= 127) as X = rint(x * 65536) = h * 65536 + l * 256 + m exactly: h, l signed bytes, m an unsigned one
__device__ __forceinline__ void split3(float x, int& h, int& l, int& m) {
    const int X = __float2int_rn(x * 65536.0f);
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);   // -32768 .. 32767
    l = r >> 8;                    // -128 .. 127
    m = r & 255;                   // 0 .. 255
}
__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (d & 0xff) << 24);
}
__device__ __forceinline__ float join3(int h, int l, int m) {   // the parts' exact int32 sums -> h + (l*256 + m)/65536
    return (float) h + (float) ((l << 8) + m) * (1.0f / 65536.0f);
}
// 2-pass exact 16-bit signed split (|x| <= 127 -> X = rint(x * 256) = h * 256 + l, h in -127..127, l in -128..127):
// 8 full bits finer than INT8 KV while cutting IMMA count by 33% and eliminating the 40-byte stack spill in i8v3.
__device__ __forceinline__ void split2(float x, int& h, int& l) {
    const int X = __float2int_rn(x * 256.0f);
    h = (X + 128) >> 8;
    l = X - (h << 8);
}
__device__ __forceinline__ float join2(int h, int l) {
    return (float) h + (float) l * (1.0f / 256.0f);
}
__device__ __forceinline__ void cp_async16_i8_ca(void* dst, const void* src, bool ok) {
#if !STRATA_PA_SM80
    (void) dst; (void) src; (void) ok;
    __trap();
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
#endif
}
// four words of four bytes each (word i = cell i) -> four words of the same byte position across the cells
__device__ __forceinline__ void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* o) {
    const uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
    const uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410);
    o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410);
    o[3] = __byte_perm(t1, t3, 0x7632);
}

// v3's shared memory: ONE stage of K and one of V per warp (a warp gathers and reads only its own 64-dim slices, so
// reusing a buffer needs only that warp's own order): K(c + 1) is gathered while the block runs softmax(c) and
// p.v(c), V(c + 1) while it runs q.k(c + 1) and softmax(c + 1); and only the 12 real head rows of the partial sums
// and p.  25.5 KB instead of v2's 45.6 KB: three blocks an SM instead of two (one block an SM ran 1.54x slower than
// two - this kernel waits on latency, not on its MMAs).
struct Smem3 {
    int8_t kv[4][2][CH2][64];   // warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[4][2][CH2];        // warp, K/V scale of the cell for the warp's group
    float part[4][G][CH2 + 1];  // q.k per dim group (the 12 head rows)
    float p[G][CH2 + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

// ---- q4v3 (Q4_0 KV, opt-in STRATA_PROMPT_ATTN_Q4_IMMA=1, sm_80+): 8 block_q4_0 per row (144 B = 9 x 16 B).
// All 4 warps stage raw packed rows into S.raw[CH2][9] via cp.async, unpack into S.kv[warp] + S.sc[warp][..][0..1],
// run Q*K^T across ks=0..1 (separate 32-dim scales), and run P*V per 32-dim block vb=0..1 so every 16x8 MMA tile stays
// strictly inside one q4_0 scale group.
struct SmemQ4 {
    int8_t kv[4][2][CH2][64];    // warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled via swz()
    uint4 raw[CH2][9];           // shared GMEM cp.async staging: 32 cells x 144 B (8 x block_q4_0)
    float sc[4][2][CH2][2];      // warp, K/V, cell, 32-dim block scale (vb = 0, 1)
    float part[4][G][CH2 + 1];   // q.k per warp
    float p[G][CH2 + 1];         // softmax weights
    long long row[CH2];          // resolved pool rows for current/next chunk
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
static_assert(sizeof(SmemQ4) <= 99 * 1024, "SmemQ4 must stay within 99 KB dynamic SMEM budget");

__global__ void __launch_bounds__(THREADS, 3) prompt_attn_q4v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                                      int page_size, float scale_log2,
                                                                      float* __restrict__ attn, int cap) {
    constexpr int Q4_BLKS = HD / QK4_0;
    constexpr int Q4_ROW_BYTES = Q4_BLKS * (int) sizeof(block_q4_0);
    constexpr int Q4_U4 = Q4_ROW_BYTES / 16;
    static_assert(Q4_ROW_BYTES == Q4_U4 * 16 && Q4_U4 == 9, "q4v3 expects HD=256 (144 B/row)");

    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemQ4& S = *reinterpret_cast<SmemQ4*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // q: 24-bit fixed-point split across 3 signed/unsigned int8 parts per (head, 64-dim warp slice)
    uint32_t qa[3][2][4];
    float qinv[2];
    {
        float x[2][2][2][4];
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G) v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rh = r & 1, kh = r >> 1;
                int hh[4], ll[4], mm[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
            }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto issue_raw = [&](const uint8_t* pool) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = t + j * THREADS;
            if (i < CH2 * Q4_U4) {
                const int cell = i / Q4_U4, pc = i % Q4_U4;
                const long long rr = S.row[cell];
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) rr * Q4_ROW_BYTES + (size_t) pc * 16 : 0;
                cp_async16(&S.raw[cell][pc], pool + off, ok);
            }
        }
    };
    auto unpack_raw = [&](int kv) {
        const uint32_t* rw = reinterpret_cast<const uint32_t*>(&S.raw[lane][0]) + warp * 9;
        const uint32_t u0 = rw[0], u1 = rw[1], u2 = rw[2], u3 = rw[3], u4 = rw[4];
        const uint32_t u5 = rw[5], u6 = rw[6], u7 = rw[7], u8 = rw[8];
        S.sc[warp][kv][lane][0] = __half2float(__ushort_as_half((uint16_t) (u0 & 0xFFFFu)));
        S.sc[warp][kv][lane][1] = __half2float(__ushort_as_half((uint16_t) (u4 >> 16)));
        int8_t* base_s = &S.kv[warp][kv][0][0];
        const uint32_t q0 = __byte_perm(u0, u1, 0x5432);
        const uint32_t q1 = __byte_perm(u1, u2, 0x5432);
        const uint32_t q2 = __byte_perm(u2, u3, 0x5432);
        const uint32_t q3 = __byte_perm(u3, u4, 0x5432);
        *reinterpret_cast<uint4*>(base_s + swz(lane, 0)) = make_uint4(
            __vsub4(q0 & 0x0F0F0F0Fu, 0x08080808u), __vsub4(q1 & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4(q2 & 0x0F0F0F0Fu, 0x08080808u), __vsub4(q3 & 0x0F0F0F0Fu, 0x08080808u));
        *reinterpret_cast<uint4*>(base_s + swz(lane, 16)) = make_uint4(
            __vsub4((q0 >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((q1 >> 4) & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4((q2 >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((q3 >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        *reinterpret_cast<uint4*>(base_s + swz(lane, 32)) = make_uint4(
            __vsub4(u5 & 0x0F0F0F0Fu, 0x08080808u), __vsub4(u6 & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4(u7 & 0x0F0F0F0Fu, 0x08080808u), __vsub4(u8 & 0x0F0F0F0Fu, 0x08080808u));
        *reinterpret_cast<uint4*>(base_s + swz(lane, 48)) = make_uint4(
            __vsub4((u5 >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((u6 >> 4) & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4((u7 >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((u8 >> 4) & 0x0F0F0F0Fu, 0x08080808u));
    };

    if (t < CH2) S.row[t] = row_of(cell_of(t));
    long long r_nxt = row_of(cell_of(CH2 + lane));
    int cell_nn = cell_of(2 * CH2 + lane);
    __syncthreads();
    if (n_chunks > 0) {
        issue_raw(p.k_q4);
        cp_async_commit();
        cp_async_wait0();
        __syncthreads();
        unpack_raw(0);
        __syncthreads();
        issue_raw(p.v_q4);
        cp_async_commit();
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        // 1. Q*K^T over this warp's two 32-dim blocks (overlaps V(ci) cp.async into S.raw)
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            const int cell = nt * 8 + gid;
            const int c = nt * 8 + 2 * tig;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                imma16832(ch, qa[0][ks], b);
                imma16832(cl, qa[1][ks], b);
                imma16832_us(cm, qa[2][ks], b);
                const float s0 = S.sc[warp][0][c][ks], s1 = S.sc[warp][0][c + 1][ks];
                sum[0] = fmaf(join3(ch[0], cl[0], cm[0]) * qinv[0], s0, sum[0]);
                sum[1] = fmaf(join3(ch[1], cl[1], cm[1]) * qinv[0], s1, sum[1]);
                sum[2] = fmaf(join3(ch[2], cl[2], cm[2]) * qinv[1], s0, sum[2]);
                sum[3] = fmaf(join3(ch[3], cl[3], cm[3]) * qinv[1], s1, sum[3]);
            }
            S.part[warp][gid][c] = sum[0];
            S.part[warp][gid][c + 1] = sum[1];
            if (gid + 8 < G) {
                S.part[warp][gid + 8][c] = sum[2];
                S.part[warp][gid + 8][c + 1] = sum[3];
            }
        }
        cp_async_wait0();
        __syncthreads();   // V(ci) in S.raw, S.part ready, all warps finished issue_raw(p.v_q4)
        if (more && t < CH2) S.row[t] = r_nxt;
        unpack_raw(1);
        __syncthreads();   // S.kv[warp][1] + S.sc[warp][1] ready; S.raw free for K(ci+1); S.row updated for ci+1
        if (more) {
            issue_raw(p.k_q4);
            cp_async_commit();
        }
        // 2. Online softmax (deterministic fixed warp reduction order; active-warp safe for any 1 <= G <= 16)
        if (t < ((G + 3) & ~3) * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = (r < G && c0 + c < n)
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = r < G ? S.mrow[r] : -INFINITY;
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                if (r < G) S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (r < G && sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // 3. P*V: two 32-dim scale blocks vb = 0..1 so each 16x8 MMA tile jj = 0..3 stays strictly inside one q4_0 block.
        // Tile jj column n = gid holds dim vb*32 + gid*4 + jj; epilogue C col 2*tig / 2*tig+1 -> vb*32 + 8*tig + {0..3,4..7}.
        {
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int vb = 0; vb < 2; ++vb) {
                uint32_t pa[3][4];
                float pinv[2];
                {
                    float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            a[r][e] = row < G ? S.p[row][cb + e] * S.sc[warp][1][cb + e][vb] : 0.0f;
                            mx[r & 1] = fmaxf(mx[r & 1], fabsf(a[r][e]));
                        }
                    }
                    float up[2];
#pragma unroll
                    for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                        for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                        up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / 127.0f);
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int hh[4], ll[4], mm[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                        pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                        pa[2][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    }
                }
                uint32_t bv[2][4];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t v4[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        v4[e] = *reinterpret_cast<const uint32_t*>(V + swz(kh * 16 + tig * 4 + e, vb * 32 + gid * 4));
                    tr4x4(v4[0], v4[1], v4[2], v4[3], &bv[kh][0]);
                }
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][jj], bv[1][jj]};
                    imma16832(ch, pa[0], b);
                    imma16832(cl, pa[1], b);
                    imma16832_us(cm, pa[2], b);
                    acc[vb * 4 + jj][0] = fmaf(acc[vb * 4 + jj][0], a0, join3(ch[0], cl[0], cm[0]) * pinv[0]);
                    acc[vb * 4 + jj][1] = fmaf(acc[vb * 4 + jj][1], a0, join3(ch[1], cl[1], cm[1]) * pinv[0]);
                    acc[vb * 4 + jj][2] = fmaf(acc[vb * 4 + jj][2], a1, join3(ch[2], cl[2], cm[2]) * pinv[1]);
                    acc[vb * 4 + jj][3] = fmaf(acc[vb * 4 + jj][3], a1, join3(ch[3], cl[3], cm[3]) * pinv[1]);
                }
            }
        }
        if (more) {
            cp_async_wait0();
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
            __syncthreads();   // K(ci+1) in S.raw and all warps finished P*V(ci)
            unpack_raw(0);
            __syncthreads();   // S.raw free for V(ci+1)
            issue_raw(p.v_q4);
            cp_async_commit();
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int vb = 0; vb < 2; ++vb) {
        const int base = dim0 + vb * 32 + 8 * tig;
        *reinterpret_cast<float4*>(attn + (size_t) gid * HD + base) =
            make_float4(acc[vb * 4 + 0][0] * i0, acc[vb * 4 + 1][0] * i0,
                        acc[vb * 4 + 2][0] * i0, acc[vb * 4 + 3][0] * i0);
        *reinterpret_cast<float4*>(attn + (size_t) gid * HD + base + 4) =
            make_float4(acc[vb * 4 + 0][1] * i0, acc[vb * 4 + 1][1] * i0,
                        acc[vb * 4 + 2][1] * i0, acc[vb * 4 + 3][1] * i0);
        if (gid + 8 < G) {
            *reinterpret_cast<float4*>(attn + (size_t) (gid + 8) * HD + base) =
                make_float4(acc[vb * 4 + 0][2] * i1, acc[vb * 4 + 1][2] * i1,
                            acc[vb * 4 + 2][2] * i1, acc[vb * 4 + 3][2] * i1);
            *reinterpret_cast<float4*>(attn + (size_t) (gid + 8) * HD + base + 4) =
                make_float4(acc[vb * 4 + 0][3] * i1, acc[vb * 4 + 1][3] * i1,
                            acc[vb * 4 + 2][3] * i1, acc[vb * 4 + 3][3] * i1);
        }
    }
}

bool launch_q4v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    if ((((uintptr_t) q | (uintptr_t) attn | (uintptr_t) pools.k_q4 | (uintptr_t) pools.v_q4) & 15u) != 0)
        return false;
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(SmemQ4);
    if (dev < 0 || dev >= 64 || bytes > 99 * 1024) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_q4v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(prompt_attn_q4v3_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_q4v3_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (q4v3): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- v3 (FP16 KV, G == 8, sm_80+): transposed 1-warp-per-query m16n8k16 with cp.async.ca 2 KiB K/V ring ----
// Placing 16 KV cells on m16n8k16 A-rows and all G = 8 query heads on B-cols eliminates the 2x M-row padding
// waste of prompt_attn_kernel<0>, keeps zero __syncthreads() in the K/V loop, transposes V in hardware via
// ldmatrix.m8n8.x4.trans, caches cross-query KV gathers in L1 (cp.async.ca), and fuses the CUDA output gate
// (qsa_prompt_attn_batch_gated) directly into the FP16 epilogue (eliminating the FP32 attn round-trip).
// STRATA_QSA_PA_V3: 1 = Ozaki hi+lo (FP32-level accuracy), 2 = single-FP16 (FlashAttention accuracy), unset or 0 = off.
// REVIEW-NV B2c: its bits differ from launch<0>, so it is opt-in on every card (it ran by default with --kv fp16 and n_q >= 256 on sm_80+).
[[maybe_unused]] constexpr int V3_WARPS = 4;
[[maybe_unused]] constexpr int V3_THREADS = V3_WARPS * 32;
[[maybe_unused]] constexpr int V3_BLOCK = 16;
[[maybe_unused]] constexpr int V3_SLICE = 64;
[[maybe_unused]] constexpr int V3_SLICES = HD / V3_SLICE;
[[maybe_unused]] constexpr int V3_AHEAD = 1;
[[maybe_unused]] constexpr int V3_RING = V3_AHEAD + 1;
[[maybe_unused]] constexpr int64_t V3_MIN_Q = 256;

[[maybe_unused]] __device__ __forceinline__ void cp_async16_ca(uint32_t smem_addr, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem_addr; (void) gmem; (void) valid;
    __trap();
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(valid ? 16 : 0) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_commit_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait1_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait0_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_trans_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x2_v3(uint32_t* b, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) b; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(smem_addr) : "memory");
#endif
}

[[maybe_unused]] __device__ __forceinline__ float rcp_exact_v3(float d) {
#if STRATA_PA_SM80
    // 2-step Newton-Raphson from rcp.approx.ftz.f32: <=0.5 ULP exact for normal d >= 1 without div.rn reg spike.
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);
    return fmaf(r, fmaf(-d, r, 1.0f), r);
#else
    return 1.0f / d;
#endif
}
[[maybe_unused]] __device__ __forceinline__ float sigmoid_gate_v3(float g) {
    // Matches engine/src/prefill/kernels.cu gate_attn_kernel to <=0.5 ULP FP16 without CALL.REL.NOINC or reg spill.
    const float e = exp2f(-fabsf(g) * 1.4426950408889634f);
    const float r = rcp_exact_v3(1.0f + e);
    return g >= 0.0f ? r : e * r;
}

template <bool OZAKI>
struct SmemFp16V3 {
    __align__(16) __half kv[V3_WARPS][V3_RING][V3_BLOCK][V3_SLICE];
    __align__(16) __half ql[V3_WARPS][8][HD];
};
template <>
struct SmemFp16V3<false> {
    __align__(16) __half kv[V3_WARPS][V3_RING][V3_BLOCK][V3_SLICE];
};

constexpr int Q4TC_ROW_U4 = 9;
constexpr int Q4TC_ROW_BYTES = Q4TC_ROW_U4 * 16;   // 144 B = 8 * sizeof(block_q4_0)

// Fast single-pass FP16-TC (OZAKI=false) warp-private SMEM: 3-slot K/V cp.async ring (6,912 B/warp) aliased per-warp
// with the 8-head epilogue buffer (8,192 B/warp) -> 32,768 B/CTA (fits 3 CTAs/SM = 96 KiB <= 100 KiB on sm_89).
struct SmemQ4F16TcFastWarp {
    union {
        __align__(16) uint4 raw[3][V3_BLOCK][Q4TC_ROW_U4];   // 3 * 16 * 144 = 6,912 B/warp
        __align__(16) float ep[G][HD];                       // 8 * 256 * 4  = 8,192 B/warp
    };
};

struct SmemQ4F16TcFast {
    SmemQ4F16TcFastWarp w[V3_WARPS];   // 4 * 8,192 = 32,768 B/CTA
};

// Compact Ozaki SMEM for POW2_PAGE=true (STRATA_QSA_PROMPT_ATTN_POW2=1): holds b=0 (chunks 0..1) of ql
// in 4 regs/thread and stores chunks 2..15 (14 * 8 * 16 halves = 3,584 B/warp) beside raw (4,608 B/warp)
// for exactly 8,192 B/warp = 32,768 B/CTA (<= 33,024 B -> 3 CTAs/SM on both sm_89 and sm_86),
// aliased cleanly with float ep[G][HD] (8,192 B/warp) for the ROT_OUT epilogue.
struct SmemQ4F16TcPow2Warp {
    union {
        struct {
            __align__(16) uint4 raw[2][V3_BLOCK][Q4TC_ROW_U4];   // 2 * 16 * 144 = 4,608 B/warp
            __align__(16) __half ql[14][8][16];                  // 14 * 8 * 16 * 2 = 3,584 B/warp
        } main;
        __align__(16) float ep[G][HD];                           // 8 * 256 * 4 = 8,192 B/warp
    };
};

struct SmemQ4F16TcPow2 {
    SmemQ4F16TcPow2Warp w[V3_WARPS];   // 4 * 8,192 = 32,768 B/CTA
};
static_assert(sizeof(SmemQ4F16TcPow2) <= 33024, "SmemQ4F16TcPow2 must stay <= 33,024 B for 3 CTAs/SM");

template <bool OZAKI, bool POW2_PAGE = false>
struct SmemQ4F16TcSelect {
    // Use compact 32,768 B SmemQ4F16TcPow2 layout for all OZAKI=true instantiations (both POW2_PAGE=false
    // and POW2_PAGE=true) so dynamic SMEM stays <= 33,024 B (3 CTAs/SM = 25% occupancy on both sm_86 and sm_89).
    using Type = SmemQ4F16TcPow2;
};
template <bool POW2_PAGE>
struct SmemQ4F16TcSelect<false, POW2_PAGE> {
    using Type = SmemQ4F16TcFast;
};

// Opt-in (STRATA_QSA_PROMPT_ATTN_POW2=1, default 0): compile-time power-of-two page_size specialization
// (shift/mask instead of runtime u32 div/mod) + <=32 KiB Ozaki SMEM for 3 CTAs/SM on sm_89 and sm_86.
[[maybe_unused]] inline bool qsa_prompt_attn_pow2_enabled() {
    const char* q4 = std::getenv("STRATA_Q4_OPT");
    if (q4 != nullptr && q4[0] == '0') return false;
    const char* v = std::getenv("STRATA_QSA_PROMPT_ATTN_POW2");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

[[maybe_unused]] inline bool q4_pa_fp16_tc_enabled() {
    static const bool on = [] {
        const char* q4 = std::getenv("STRATA_Q4_OPT");
        if (q4 != nullptr && q4[0] == '0') return false;
        const char* v = std::getenv("STRATA_QWEN4_PA_FP16_TC");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Opt-in (STRATA_QWEN4_PA_F16TC_FAST=1, default 0): single-pass FP16-TC (OZAKI=false) with 3-slot K/V cp.async
// ring and 32 KiB SMEM/CTA (3 CTAs/SM on sm_89) while keeping FP16 Q/P + FP32 accumulation and power-of-two prescale.
[[maybe_unused]] inline bool q4_pa_f16tc_fast_enabled() {
    static const bool on = [] {
        const char* q4 = std::getenv("STRATA_Q4_OPT");
        if (q4 != nullptr && q4[0] == '0') return false;
        const char* v = std::getenv("STRATA_QWEN4_PA_F16TC_FAST");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Minimum n_q to dispatch prompt_attn_q4_f16tc_kernel (V3_WARPS = 4 queries/CTA; below V3_MIN_Q = 256 CTAs
// under-fill sm_89's 128 SMs and are slower than launch<4>, while also keeping short prompts bit-identical to launch<4>).
[[maybe_unused]] inline int64_t q4_pa_fp16_tc_min_nq() {
    static const int64_t v = []() -> int64_t {
        const char* e = std::getenv("STRATA_QWEN4_PA_FP16_TC_MIN_NQ");
        if (e == nullptr || *e == '\0') return V3_MIN_Q;
        char* end = nullptr;
        const long long parsed = std::strtoll(e, &end, 10);
        if (end == e || *end != '\0' || parsed < 1) return V3_MIN_Q;
        return (int64_t) parsed;
    }();
    return v;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t hsub2_q4tc(uint32_t a, uint32_t b) {
#if STRATA_PA_SM80
    uint32_t r;
    asm("sub.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
#else
    (void) a; (void) b;
    __trap();
    return 0u;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t q4_lo_h2(uint16_t w) {
    // 0x6400 is 1024.0 in FP16; adding n in 0..15 yields exact 1024 + n, subtracting 0x6408 (1032.0) yields n - 8.
    const uint32_t u = ((uint32_t) (w & 0x000Fu) | ((uint32_t) (w & 0x0F00u) << 8)) | 0x64006400u;
    return hsub2_q4tc(u, 0x64086408u);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t q4_hi_h2(uint16_t w) {
    const uint32_t u = (((uint32_t) (w & 0x00F0u) >> 4) | ((uint32_t) (w & 0xF000u) << 4)) | 0x64006400u;
    return hsub2_q4tc(u, 0x64086408u);
}

// Fast pair unpack when two bytes are already in bits [0..7] and [16..23] (1 LOP3 + 1 HSUB2 per half2).
[[maybe_unused]] __device__ __forceinline__ uint32_t q4_pair_lo_h2(uint32_t pair) {
    return hsub2_q4tc((pair & 0x000F000Fu) | 0x64006400u, 0x64086408u);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t q4_pair_hi_h2(uint32_t pair) {
    return hsub2_q4tc(((pair >> 4) & 0x000F000Fu) | 0x64006400u, 0x64086408u);
}

[[maybe_unused]] __device__ __forceinline__ float exp2_approx_q4tc(float x) {
#if STRATA_PA_SM80
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

template <bool GATE, bool ROT_OUT, bool OZAKI = true, bool POW2_PAGE = false>
__global__ void __launch_bounds__(V3_THREADS, 3)
prompt_attn_q4_f16tc_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                            float* __restrict__ attn, int cap, int n_q_chunk, const float* __restrict__ qf,
                            uint16_t* __restrict__ o16, int64_t ld16) {
    static_assert(!ROT_OUT || GATE, "ROT_OUT requires GATE");
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) attn; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        using SmemT = typename SmemQ4F16TcSelect<OZAKI, POW2_PAGE>::Type;
        extern __shared__ __align__(16) unsigned char smem_raw[];
        SmemT& S = *reinterpret_cast<SmemT*>(smem_raw);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int qi = (int) blockIdx.x * V3_WARPS + warp;
        const int kvh = (int) blockIdx.y;
        if (qi >= n_q_chunk) return;

        const int n_head = n_kv_heads * G;
        const float* const q_row = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        const int32_t* const id_row = ids + (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const int matrix = lane >> 3;
        const int matrix_row = lane & 7;

        // Power-of-two prescale of q into [8192, 16384) so FP16 halves avoid overflow and subnormals.
        float qm = 0.0f;
#pragma unroll
        for (int i = 0; i < (G * HD) / (32 * 4); ++i) {
            const float4 v = *reinterpret_cast<const float4*>(q_row + (size_t) (i * 32 + lane) * 4);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = qm > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = qm > 0.0f ? ldexpf(scale_log2, qe - 14) : 0.0f;

        uint32_t qh_reg[HD / 8];
        uint32_t ql_b0[4];
#pragma unroll
        for (int i = 0; i < HD / 8; ++i) {
            const int col = 8 * i + 2 * tig;
            float2 v = *reinterpret_cast<const float2*>(q_row + (size_t) gid * HD + col);
            v.x *= qup;
            v.y *= qup;
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qh_reg[i] = *reinterpret_cast<const uint32_t*>(&hi);
            if constexpr (OZAKI) {
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
                if (i < 4) {
                    ql_b0[i] = *reinterpret_cast<const uint32_t*>(&lo);
                } else {
                    const int c_idx = (i >> 1) - 2;
                    const int sub_swz = (i & 1) ^ ((gid >> 2) & 1);
                    *reinterpret_cast<uint32_t*>(&S.w[warp].main.ql[c_idx][gid][sub_swz * 8 + 2 * tig]) =
                        *reinterpret_cast<const uint32_t*>(&lo);
                }
            }
        }
        if constexpr (OZAKI) __syncwarp();

        float acc[HD / 16][4];
#pragma unroll
        for (int dt = 0; dt < HD / 16; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
        float m_row0 = -INFINITY, m_row1 = -INFINITY;
        float l_sum0 = 0.0f, l_sum1 = 0.0f;

        if (n > 0) {
            const bool pow2_pg = POW2_PAGE ? true : ((page_size & (page_size - 1)) == 0);
            const int pg_shift = __ffs(page_size) - 1;
            const int pg_mask = page_size - 1;
            auto lookup_row = [&](int c) -> int32_t {
                if (c >= n) return -1;
                const int cell = __ldg(id_row + c);
                if (cell < 0) return -1;
                int pg_idx, pg_off;
                if constexpr (POW2_PAGE) {
                    pg_idx = cell >> pg_shift;
                    pg_off = cell & pg_mask;
                } else {
                    pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
                    pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
                }
                const int page = __ldg(p.page_table + pg_idx);
                if constexpr (POW2_PAGE) {
                    return page >= 0 ? (((page * n_kv_heads + kvh) << pg_shift) + pg_off) : -1;
                } else {
                    return page >= 0 ? (page * n_kv_heads + kvh) * page_size + pg_off : -1;
                }
            };

            auto issue_kv = [&](const uint8_t* pool, uint32_t slot, int32_t row_id_self) {
                const int u = lane & 7;
                const int r0 = lane >> 3;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int row = k * 4 + r0;
                    const int32_t rr = __shfl_sync(0xffffffffu, row_id_self, row);
                    const bool ok = rr >= 0;
                    const uint32_t dst = slot + (uint32_t) (row * Q4TC_ROW_BYTES + u * 16);
                    const void* src = pool + (ok ? (size_t) rr * Q4TC_ROW_BYTES + (size_t) u * 16 : (size_t) 0);
                    cp_async16_ca(dst, src, ok);
                }
                if (lane < V3_BLOCK) {
                    const bool ok = row_id_self >= 0;
                    const uint32_t dst = slot + (uint32_t) (lane * Q4TC_ROW_BYTES + 8 * 16);
                    const void* src = pool + (ok ? (size_t) row_id_self * Q4TC_ROW_BYTES + (size_t) 8 * 16 : (size_t) 0);
                    cp_async16_ca(dst, src, ok);
                }
                cp_async_commit_v3();
            };

            if constexpr (OZAKI) {
                constexpr uint32_t kOzakiSlotBytes = (uint32_t) (V3_BLOCK * Q4TC_ROW_BYTES);
                const uint32_t k_slot = (uint32_t) __cvta_generic_to_shared(&S.w[warp].main.raw[0][0][0]);
                const uint8_t* const k_base = reinterpret_cast<const uint8_t*>(&S.w[warp].main.raw[0][0][0]);

                int32_t row_id_cur = lane < V3_BLOCK ? lookup_row(lane) : -1;
                issue_kv(p.k_q4, k_slot, row_id_cur);

                for (int c0 = 0; c0 < n; c0 += V3_BLOCK) {
                    const int32_t row_id_next = (c0 + V3_BLOCK < n && lane < V3_BLOCK) ? lookup_row(c0 + V3_BLOCK + lane) : -1;
                    issue_kv(p.v_q4, k_slot + kOzakiSlotBytes, row_id_cur);
                    cp_async_wait1_v3();
                    __syncwarp();

                    // 1. S = Q * K^T (8 block_q4_0 per row; low nibbles = k16=0, high nibbles = k16=1).
                    // Live-range tightened per block b (deferred d0/d1 load + zero-cost scheduler fence) to keep
                    // registers <= 168 with 0 spills and 3 CTAs/SM (25% occ) on both sm_86 and sm_89.
                    const uint32_t ql_base = (uint32_t) __cvta_generic_to_shared(&S.w[warp].main.ql[0][0][0]);
                    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int b = 0; b < HD / QK4_0; ++b) {
                        const uint8_t* const k0 = k_base + gid * Q4TC_ROW_BYTES + b * (int) sizeof(block_q4_0);
                        const uint8_t* const k1 = k0 + 8 * Q4TC_ROW_BYTES;
                        const uint16_t w0_a = *reinterpret_cast<const uint16_t*>(k0 + 2 + 2 * tig);
                        const uint16_t w1_a = *reinterpret_cast<const uint16_t*>(k1 + 2 + 2 * tig);
                        const uint16_t w0_b = *reinterpret_cast<const uint16_t*>(k0 + 10 + 2 * tig);
                        const uint16_t w1_b = *reinterpret_cast<const uint16_t*>(k1 + 10 + 2 * tig);

                        float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float slo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        {
                            const uint32_t ka[4] = {q4_lo_h2(w0_a), q4_lo_h2(w1_a), q4_lo_h2(w0_b), q4_lo_h2(w1_b)};
                            const int chunk = 2 * b;
                            const uint32_t qb_hi[2] = {qh_reg[2 * chunk], qh_reg[2 * chunk + 1]};
                            uint32_t qb_lo[2];
                            if (b == 0) {
                                qb_lo[0] = ql_b0[0];
                                qb_lo[1] = ql_b0[1];
                            } else {
                                const int c_idx = chunk - 2;
                                const int sub_swz = (matrix & 1) ^ ((matrix_row >> 2) & 1);
                                ldmatrix_x2_v3(qb_lo, ql_base + (uint32_t) (((c_idx * 8 + matrix_row) * 16 + sub_swz * 8) * 2));
                            }
                            mma16816(sh, ka, qb_hi);
                            mma16816(slo, ka, qb_lo);
                        }
                        {
                            const uint32_t ka[4] = {q4_hi_h2(w0_a), q4_hi_h2(w1_a), q4_hi_h2(w0_b), q4_hi_h2(w1_b)};
                            const int chunk = 2 * b + 1;
                            const uint32_t qb_hi[2] = {qh_reg[2 * chunk], qh_reg[2 * chunk + 1]};
                            uint32_t qb_lo[2];
                            if (b == 0) {
                                qb_lo[0] = ql_b0[2];
                                qb_lo[1] = ql_b0[3];
                            } else {
                                const int c_idx = chunk - 2;
                                const int sub_swz = (matrix & 1) ^ ((matrix_row >> 2) & 1);
                                ldmatrix_x2_v3(qb_lo, ql_base + (uint32_t) (((c_idx * 8 + matrix_row) * 16 + sub_swz * 8) * 2));
                            }
                            mma16816(sh, ka, qb_hi);
                            mma16816(slo, ka, qb_lo);
                        }
                        const float d0 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(k0)));
                        const float d1 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(k1)));
                        sc[0] = fmaf(sh[0] + slo[0], d0, sc[0]);
                        sc[1] = fmaf(sh[1] + slo[1], d0, sc[1]);
                        sc[2] = fmaf(sh[2] + slo[2], d1, sc[2]);
                        sc[3] = fmaf(sh[3] + slo[3], d1, sc[3]);
                        asm volatile("" : "+f"(sc[0]), "+f"(sc[1]), "+f"(sc[2]), "+f"(sc[3]));
                    }

                    // 2. Online softmax across the 16 cells of this block in registers.
                    const bool v0 = (c0 + gid) < n;
                    const bool v1 = (c0 + gid + 8) < n;
                    const float s00 = v0 ? sc[0] * qdown : -INFINITY;
                    const float s01 = v0 ? sc[1] * qdown : -INFINITY;
                    const float s10 = v1 ? sc[2] * qdown : -INFINITY;
                    const float s11 = v1 ? sc[3] * qdown : -INFINITY;

                    float mx0 = fmaxf(s00, s10);
                    float mx1 = fmaxf(s01, s11);
#pragma unroll
                    for (int o = 4; o <= 16; o <<= 1) {
                        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                    }
                    const float m_old0 = m_row0, m_old1 = m_row1;
                    m_row0 = fmaxf(m_old0, mx0);
                    m_row1 = fmaxf(m_old1, mx1);
                    const float a0 = m_old0 == -INFINITY ? 0.0f : exp2f(m_old0 - m_row0);
                    const float a1 = m_old1 == -INFINITY ? 0.0f : exp2f(m_old1 - m_row1);
                    const float p00 = s00 == -INFINITY ? 0.0f : exp2f(s00 - m_row0);
                    const float p01 = s01 == -INFINITY ? 0.0f : exp2f(s01 - m_row1);
                    const float p10 = s10 == -INFINITY ? 0.0f : exp2f(s10 - m_row0);
                    const float p11 = s11 == -INFINITY ? 0.0f : exp2f(s11 - m_row1);

                    float sum0 = p00 + p10;
                    float sum1 = p01 + p11;
#pragma unroll
                    for (int o = 4; o <= 16; o <<= 1) {
                        sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                        sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
                    }
                    l_sum0 = fmaf(l_sum0, a0, sum0);
                    l_sum1 = fmaf(l_sum1, a1, sum1);

                    if (c0 > 0 && __any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                        for (int dt = 0; dt < HD / 16; ++dt) {
                            acc[dt][0] *= a0;
                            acc[dt][1] *= a1;
                            acc[dt][2] *= a0;
                            acc[dt][3] *= a1;
                        }
                    }

                    // Wait for V(c0) in v_slot; K(c0) reads are finished so we can overlap K(c0+16) into k_slot during P*V.
                    cp_async_wait0_v3();
                    __syncwarp();
                    if (c0 + V3_BLOCK < n) issue_kv(p.k_q4, k_slot, row_id_next);

                    // 3. O = P * V (each block_q4_0 b=0..7 folds dv into P in FP32 + Ozaki hi/lo split, exact (q-8) in half2).
                    // Single base pointer vc_base + exact IEEE-754 power-of-two scaling + per-block scheduling fence
                    // eliminates sm_86 register inflation (193 -> <=168 regs, 0 spills, 0-ULP bit-exact).
                    const uint8_t* const v_base = k_base + kOzakiSlotBytes;
                    const uint8_t* const vc_base = v_base + (2 * tig) * Q4TC_ROW_BYTES + 2 + gid;
                    const int src0 = (tig << 3) | (gid >> 1);
                    const int src1 = src0 | 4;
                    const uint32_t prmt_sel = (gid & 1) ? 0x7632u : 0x5410u;
#pragma unroll
                    for (int b = 0; b < HD / QK4_0; ++b) {
                        const int boff = b * (int) sizeof(block_q4_0);
                        const uint8_t* const vb0 = v_base + gid * Q4TC_ROW_BYTES + boff;
                        const float dv0 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(vb0)));
                        const float dv1 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(vb0 + 8 * Q4TC_ROW_BYTES)));
                        float dm = fmaxf(fabsf(dv0), fabsf(dv1));
#pragma unroll
                        for (int o = 4; o <= 16; o <<= 1) dm = fmaxf(dm, __shfl_xor_sync(0xffffffffu, dm, o));
                        // Exact IEEE-754 power-of-two scaling (bit-identical to frexpf + 2x ldexpf for all finite FP16 dv).
                        const uint32_t dm_exp = __float_as_uint(dm) & 0x7F800000u;
                        const float dup = dm > 0.0f ? __uint_as_float(0x85800000u - dm_exp) : 0.0f;
                        const float ddown = dm > 0.0f ? __uint_as_float(dm_exp - 0x06800000u) : 0.0f;

                        const float sd0 = dv0 * dup, sd1 = dv1 * dup;
                        const float sp00 = p00 * sd0, sp01 = p01 * sd0;
                        const float sp10 = p10 * sd1, sp11 = p11 * sd1;
                        const __half2 h0 = __floats2half2_rn(sp00, sp01);
                        const __half2 h1 = __floats2half2_rn(sp10, sp11);
                        const uint32_t rh0 = *reinterpret_cast<const uint32_t*>(&h0);
                        const uint32_t rh1 = *reinterpret_cast<const uint32_t*>(&h1);
                        const float2 f0 = __half22float2(h0);
                        const float2 f1 = __half22float2(h1);
                        const __half2 l0 = __floats2half2_rn(sp00 - f0.x, sp01 - f0.y);
                        const __half2 l1 = __floats2half2_rn(sp10 - f1.x, sp11 - f1.y);
                        const uint32_t rl0 = *reinterpret_cast<const uint32_t*>(&l0);
                        const uint32_t rl1 = *reinterpret_cast<const uint32_t*>(&l1);
                        const uint32_t pbh[2] = {
                            __byte_perm(__shfl_sync(0xffffffffu, rh0, src0), __shfl_sync(0xffffffffu, rh0, src1), prmt_sel),
                            __byte_perm(__shfl_sync(0xffffffffu, rh1, src0), __shfl_sync(0xffffffffu, rh1, src1), prmt_sel),
                        };
                        const uint32_t pbl[2] = {
                            __byte_perm(__shfl_sync(0xffffffffu, rl0, src0), __shfl_sync(0xffffffffu, rl0, src1), prmt_sel),
                            __byte_perm(__shfl_sync(0xffffffffu, rl1, src0), __shfl_sync(0xffffffffu, rl1, src1), prmt_sel),
                        };

                        const uint16_t w_d0_c01 = (uint16_t) vc_base[boff] | ((uint16_t) vc_base[boff + Q4TC_ROW_BYTES] << 8);
                        const uint16_t w_d1_c01 = (uint16_t) vc_base[boff + 8] | ((uint16_t) vc_base[boff + Q4TC_ROW_BYTES + 8] << 8);
                        const uint16_t w_d0_c23 = (uint16_t) vc_base[boff + 8 * Q4TC_ROW_BYTES] | ((uint16_t) vc_base[boff + 9 * Q4TC_ROW_BYTES] << 8);
                        const uint16_t w_d1_c23 = (uint16_t) vc_base[boff + 8 * Q4TC_ROW_BYTES + 8] | ((uint16_t) vc_base[boff + 9 * Q4TC_ROW_BYTES + 8] << 8);

                        {
                            const uint32_t va[4] = {q4_lo_h2(w_d0_c01), q4_lo_h2(w_d1_c01), q4_lo_h2(w_d0_c23), q4_lo_h2(w_d1_c23)};
                            float tmph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            float tmpl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(tmph, va, pbh);
                            mma16816(tmpl, va, pbl);
                            const int dt = 2 * b;
                            acc[dt][0] += (tmph[0] + tmpl[0]) * ddown;
                            acc[dt][1] += (tmph[1] + tmpl[1]) * ddown;
                            acc[dt][2] += (tmph[2] + tmpl[2]) * ddown;
                            acc[dt][3] += (tmph[3] + tmpl[3]) * ddown;
                        }
                        {
                            const uint32_t va[4] = {q4_hi_h2(w_d0_c01), q4_hi_h2(w_d1_c01), q4_hi_h2(w_d0_c23), q4_hi_h2(w_d1_c23)};
                            float tmph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            float tmpl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(tmph, va, pbh);
                            mma16816(tmpl, va, pbl);
                            const int dt = 2 * b + 1;
                            acc[dt][0] += (tmph[0] + tmpl[0]) * ddown;
                            acc[dt][1] += (tmph[1] + tmpl[1]) * ddown;
                            acc[dt][2] += (tmph[2] + tmpl[2]) * ddown;
                            acc[dt][3] += (tmph[3] + tmpl[3]) * ddown;
                        }
                        asm volatile(""
                                     : "+f"(acc[2 * b][0]), "+f"(acc[2 * b][1]), "+f"(acc[2 * b][2]), "+f"(acc[2 * b][3]),
                                       "+f"(acc[2 * b + 1][0]), "+f"(acc[2 * b + 1][1]), "+f"(acc[2 * b + 1][2]), "+f"(acc[2 * b + 1][3]));
                    }
                    __syncwarp();
                    row_id_cur = row_id_next;
                }
            } else {
                // OZAKI=false: 3-slot K/V cp.async ring keeping 2 async groups in flight across Q*K^T and P*V,
                // single-pass FP16-TC with FP32 accumulation and exact power-of-two prescaling (32 KiB SMEM/CTA).
                constexpr uint32_t kSlotStride = (uint32_t) (V3_BLOCK * Q4TC_ROW_BYTES);
                const uint32_t raw_u32 = (uint32_t) __cvta_generic_to_shared(&S.w[warp].raw[0][0][0]);
                const uint8_t* const raw_ptr = reinterpret_cast<const uint8_t*>(&S.w[warp].raw[0][0][0]);

                int32_t row_id_cur = lane < V3_BLOCK ? lookup_row(lane) : -1;
                int32_t row_id_next = (V3_BLOCK < n && lane < V3_BLOCK) ? lookup_row(V3_BLOCK + lane) : -1;
                uint32_t off_k = 0u;
                uint32_t off_v = kSlotStride;
                uint32_t off_f = 2u * kSlotStride;
                issue_kv(p.k_q4, raw_u32 + off_k, row_id_cur);
                issue_kv(p.v_q4, raw_u32 + off_v, row_id_cur);

                for (int c0 = 0; c0 < n; c0 += V3_BLOCK) {
                    const bool has_next = (c0 + V3_BLOCK) < n;
                    cp_async_wait1_v3();
                    __syncwarp();
                    if (has_next) issue_kv(p.k_q4, raw_u32 + off_f, row_id_next);

                    // 1. S = Q * K^T (single FP16-TC pass, FP32 accumulation).
                    const uint8_t* const k_base = raw_ptr + off_k;
                    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int b = 0; b < HD / QK4_0; ++b) {
                        const uint8_t* const k0 = k_base + gid * Q4TC_ROW_BYTES + b * (int) sizeof(block_q4_0);
                        const uint8_t* const k1 = k0 + 8 * Q4TC_ROW_BYTES;
                        const float d0 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(k0)));
                        const float d1 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(k1)));
                        const uint32_t p0_a = __byte_perm(*reinterpret_cast<const uint16_t*>(k0 + 2 + 2 * tig), 0u, 0x4140u);
                        const uint32_t p1_a = __byte_perm(*reinterpret_cast<const uint16_t*>(k1 + 2 + 2 * tig), 0u, 0x4140u);
                        const uint32_t p0_b = __byte_perm(*reinterpret_cast<const uint16_t*>(k0 + 10 + 2 * tig), 0u, 0x4140u);
                        const uint32_t p1_b = __byte_perm(*reinterpret_cast<const uint16_t*>(k1 + 10 + 2 * tig), 0u, 0x4140u);

                        float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        {
                            const uint32_t ka[4] = {q4_pair_lo_h2(p0_a), q4_pair_lo_h2(p1_a), q4_pair_lo_h2(p0_b), q4_pair_lo_h2(p1_b)};
                            const int chunk = 2 * b;
                            const uint32_t qb_hi[2] = {qh_reg[2 * chunk], qh_reg[2 * chunk + 1]};
                            mma16816(sh, ka, qb_hi);
                        }
                        {
                            const uint32_t ka[4] = {q4_pair_hi_h2(p0_a), q4_pair_hi_h2(p1_a), q4_pair_hi_h2(p0_b), q4_pair_hi_h2(p1_b)};
                            const int chunk = 2 * b + 1;
                            const uint32_t qb_hi[2] = {qh_reg[2 * chunk], qh_reg[2 * chunk + 1]};
                            mma16816(sh, ka, qb_hi);
                        }
                        sc[0] = fmaf(sh[0], d0, sc[0]);
                        sc[1] = fmaf(sh[1], d0, sc[1]);
                        sc[2] = fmaf(sh[2], d1, sc[2]);
                        sc[3] = fmaf(sh[3], d1, sc[3]);
                    }

                    // 2. Online softmax across the 16 cells of this block in registers (1-instr MUFU.EX2).
                    const bool v0 = (c0 + gid) < n;
                    const bool v1 = (c0 + gid + 8) < n;
                    const float s00 = v0 ? sc[0] * qdown : -INFINITY;
                    const float s01 = v0 ? sc[1] * qdown : -INFINITY;
                    const float s10 = v1 ? sc[2] * qdown : -INFINITY;
                    const float s11 = v1 ? sc[3] * qdown : -INFINITY;

                    float mx0 = fmaxf(s00, s10);
                    float mx1 = fmaxf(s01, s11);
#pragma unroll
                    for (int o = 4; o <= 16; o <<= 1) {
                        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                    }
                    const float m_old0 = m_row0, m_old1 = m_row1;
                    m_row0 = fmaxf(m_old0, mx0);
                    m_row1 = fmaxf(m_old1, mx1);
                    const float a0 = m_old0 == -INFINITY ? 0.0f : exp2_approx_q4tc(m_old0 - m_row0);
                    const float a1 = m_old1 == -INFINITY ? 0.0f : exp2_approx_q4tc(m_old1 - m_row1);
                    const float p00 = s00 == -INFINITY ? 0.0f : exp2_approx_q4tc(s00 - m_row0);
                    const float p01 = s01 == -INFINITY ? 0.0f : exp2_approx_q4tc(s01 - m_row1);
                    const float p10 = s10 == -INFINITY ? 0.0f : exp2_approx_q4tc(s10 - m_row0);
                    const float p11 = s11 == -INFINITY ? 0.0f : exp2_approx_q4tc(s11 - m_row1);

                    float sum0 = p00 + p10;
                    float sum1 = p01 + p11;
#pragma unroll
                    for (int o = 4; o <= 16; o <<= 1) {
                        sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                        sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
                    }
                    l_sum0 = fmaf(l_sum0, a0, sum0);
                    l_sum1 = fmaf(l_sum1, a1, sum1);

                    if (c0 > 0 && __any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                        for (int dt = 0; dt < HD / 16; ++dt) {
                            acc[dt][0] *= a0;
                            acc[dt][1] *= a1;
                            acc[dt][2] *= a0;
                            acc[dt][3] *= a1;
                        }
                    }

                    // Wait for V(c0) in off_v (keeping K(c0+16) in flight when has_next);
                    // __syncwarp() also ensures all K(c0) reads from off_k finished before V(c0+16) reuses off_k.
                    if (has_next) cp_async_wait1_v3();
                    else cp_async_wait0_v3();
                    __syncwarp();
                    if (has_next) issue_kv(p.v_q4, raw_u32 + off_k, row_id_next);

                    const int32_t row_id_next2 =
                        (c0 + 2 * V3_BLOCK < n && lane < V3_BLOCK) ? lookup_row(c0 + 2 * V3_BLOCK + lane) : -1;

                    // 3. O = P * V (single FP16-TC pass, bit-level exact power-of-two dv prescale, LOP3 q4 unpack).
                    const uint8_t* const v_base = raw_ptr + off_v;
                    const int src0 = (tig << 3) | (gid >> 1);
                    const int src1 = src0 | 4;
                    const uint32_t prmt_sel = (gid & 1) ? 0x7632u : 0x5410u;
#pragma unroll
                    for (int b = 0; b < HD / QK4_0; ++b) {
                        const uint8_t* const vb0 = v_base + gid * Q4TC_ROW_BYTES + b * (int) sizeof(block_q4_0);
                        const uint8_t* const vb1 = vb0 + 8 * Q4TC_ROW_BYTES;
                        const float dv0 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(vb0)));
                        const float dv1 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(vb1)));
                        float dm = fmaxf(fabsf(dv0), fabsf(dv1));
#pragma unroll
                        for (int o = 4; o <= 16; o <<= 1) dm = fmaxf(dm, __shfl_xor_sync(0xffffffffu, dm, o));
                        // Exact IEEE-754 power-of-two scaling (bit-identical to frexpf + 2x ldexpf for all finite FP16 dv).
                        const uint32_t dm_exp = __float_as_uint(dm) & 0x7F800000u;
                        const float dup = dm > 0.0f ? __uint_as_float(0x85800000u - dm_exp) : 0.0f;
                        const float ddown = dm > 0.0f ? __uint_as_float(dm_exp - 0x06800000u) : 0.0f;

                        const float sd0 = dv0 * dup, sd1 = dv1 * dup;
                        const float sp00 = p00 * sd0, sp01 = p01 * sd0;
                        const float sp10 = p10 * sd1, sp11 = p11 * sd1;
                        const __half2 h0 = __floats2half2_rn(sp00, sp01);
                        const __half2 h1 = __floats2half2_rn(sp10, sp11);
                        const uint32_t rh0 = *reinterpret_cast<const uint32_t*>(&h0);
                        const uint32_t rh1 = *reinterpret_cast<const uint32_t*>(&h1);
                        const uint32_t pbh[2] = {
                            __byte_perm(__shfl_sync(0xffffffffu, rh0, src0), __shfl_sync(0xffffffffu, rh0, src1), prmt_sel),
                            __byte_perm(__shfl_sync(0xffffffffu, rh1, src0), __shfl_sync(0xffffffffu, rh1, src1), prmt_sel),
                        };

                        const uint8_t* const vc0 = v_base + (2 * tig) * Q4TC_ROW_BYTES + b * (int) sizeof(block_q4_0) + 2;
                        const uint8_t* const vc1 = vc0 + Q4TC_ROW_BYTES;
                        const uint8_t* const vc2 = vc0 + 8 * Q4TC_ROW_BYTES;
                        const uint8_t* const vc3 = vc2 + Q4TC_ROW_BYTES;
                        const uint32_t p_d0_c01 = (uint32_t) vc0[gid] | ((uint32_t) vc1[gid] << 16);
                        const uint32_t p_d1_c01 = (uint32_t) vc0[gid + 8] | ((uint32_t) vc1[gid + 8] << 16);
                        const uint32_t p_d0_c23 = (uint32_t) vc2[gid] | ((uint32_t) vc3[gid] << 16);
                        const uint32_t p_d1_c23 = (uint32_t) vc2[gid + 8] | ((uint32_t) vc3[gid + 8] << 16);

                        {
                            const uint32_t va[4] = {q4_pair_lo_h2(p_d0_c01), q4_pair_lo_h2(p_d1_c01), q4_pair_lo_h2(p_d0_c23), q4_pair_lo_h2(p_d1_c23)};
                            float tmph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(tmph, va, pbh);
                            const int dt = 2 * b;
                            acc[dt][0] = fmaf(tmph[0], ddown, acc[dt][0]);
                            acc[dt][1] = fmaf(tmph[1], ddown, acc[dt][1]);
                            acc[dt][2] = fmaf(tmph[2], ddown, acc[dt][2]);
                            acc[dt][3] = fmaf(tmph[3], ddown, acc[dt][3]);
                        }
                        {
                            const uint32_t va[4] = {q4_pair_hi_h2(p_d0_c01), q4_pair_hi_h2(p_d1_c01), q4_pair_hi_h2(p_d0_c23), q4_pair_hi_h2(p_d1_c23)};
                            float tmph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(tmph, va, pbh);
                            const int dt = 2 * b + 1;
                            acc[dt][0] = fmaf(tmph[0], ddown, acc[dt][0]);
                            acc[dt][1] = fmaf(tmph[1], ddown, acc[dt][1]);
                            acc[dt][2] = fmaf(tmph[2], ddown, acc[dt][2]);
                            acc[dt][3] = fmaf(tmph[3], ddown, acc[dt][3]);
                        }
                    }
                    __syncwarp();
                    const uint32_t next_k = off_f;
                    const uint32_t next_v = off_k;
                    const uint32_t next_f = off_v;
                    off_k = next_k;
                    off_v = next_v;
                    off_f = next_f;
                    row_id_next = row_id_next2;
                }
            }
            cp_async_wait0_v3();
            __syncwarp();
        }

        // Epilogue (warp-private, zero __syncthreads so early warp exit on qi >= n_q_chunk is always safe).
        const float inv0 = l_sum0 > 0.0f ? rcp_exact_v3(l_sum0) : 0.0f;
        const float inv1 = l_sum1 > 0.0f ? rcp_exact_v3(l_sum1) : 0.0f;
        int qi_e = (int) blockIdx.x * V3_WARPS + warp;
        asm("" : "+r"(qi_e));
        const int kvh_e = (int) blockIdx.y;
        const int nh_e = n_kv_heads * G;
        float* const attn_row = GATE ? nullptr : (attn + (size_t) qi_e * nh_e * HD + (size_t) kvh_e * G * HD);
        const float* const qf_base = GATE ? (qf + (size_t) qi_e * nh_e * (2 * HD) + (size_t) kvh_e * G * (2 * HD) + HD) : nullptr;
        uint16_t* const o16_base = GATE ? (o16 + (size_t) qi_e * ld16 + (size_t) kvh_e * G * HD) : nullptr;

        if constexpr (GATE && ROT_OUT) {
            // Stage all 8 heads into dead warp-private SMEM with (d ^ (hh << 3)) XOR swizzle
            // (zero bank conflicts on write and read, releasing all 64 acc regs before fwht256).
            static_assert(sizeof(S.w[0]) >= (size_t) G * HD * sizeof(float), "S.w[warp] fits all G heads");
            float (*ep_even)[HD] = &S.w[warp].ep[0];
            float (*ep_odd)[HD] = &S.w[warp].ep[G / 2];
            const int swz_w = tig << 3;
#pragma unroll
            for (int tile = 0; tile < HD / 16; ++tile) {
                const int d0 = tile * 16 + gid;
                const int d1 = d0 + 8;
                ep_even[tig][d0 ^ swz_w] = acc[tile][0] * inv0;
                ep_odd[tig][d0 ^ swz_w] = acc[tile][1] * inv1;
                ep_even[tig][d1 ^ swz_w] = acc[tile][2] * inv0;
                ep_odd[tig][d1 ^ swz_w] = acc[tile][3] * inv1;
            }
            __syncwarp();
#pragma unroll 1
            for (int h = 0; h < G; ++h) {
                const int hh = h >> 1;
                const int swz_r = hh << 3;
                const float* const src_h = (h & 1) ? ep_odd[hh] : ep_even[hh];
                float reg[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = i * 32 + lane;
                    reg[i] = src_h[d ^ swz_r] * (1.0f / 16.0f);
                }
#pragma unroll
                for (int b = 1; b < 32; b <<= 1) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float v = reg[j], v2 = __shfl_xor_sync(0xffffffffu, v, b, 32);
                        reg[j] = (lane & b) == 0 ? v + v2 : v2 - v;
                    }
                }
#pragma unroll
                for (int b = 32; b < 256; b <<= 1) {
                    const int stp = b / 32;
#pragma unroll
                    for (int j = 0; j < 8; j += 2 * stp) {
#pragma unroll
                        for (int k = 0; k < stp; ++k) {
                            const float x = reg[j + k], y = reg[j + k + stp];
                            reg[j + k] = x + y;
                            reg[j + k + stp] = x - y;
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = i * 32 + lane;
                    const float g = qf_base[(size_t) h * (2 * HD) + d];
                    o16_base[(size_t) h * HD + d] = __half_as_ushort(__float2half_rn(reg[i] * sigmoid_gate_v3(g)));
                }
            }
        } else {
            // Coalesced epilogue staged through warp-private SMEM (8 x 68 floats = 2,176 B <= 4,608 B).
            float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.w[warp].ep[0][0]);
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int tile = pass * 4 + dt;
                    const int dl0 = dt * 16 + gid;
                    const int dl1 = dl0 + 8;
                    ep[2 * tig][dl0] = acc[tile][0] * inv0;
                    ep[2 * tig + 1][dl0] = acc[tile][1] * inv1;
                    ep[2 * tig][dl1] = acc[tile][2] * inv0;
                    ep[2 * tig + 1][dl1] = acc[tile][3] * inv1;
                }
                __syncwarp();
                const int d_abs = pass * 64 + 2 * lane;
#pragma unroll 1
                for (int h = 0; h < G; ++h) {
                    const float a0 = ep[h][2 * lane];
                    const float a1 = ep[h][2 * lane + 1];
                    if constexpr (GATE) {
                        const float2 gv = *reinterpret_cast<const float2*>(qf_base + (size_t) h * (2 * HD) + d_abs);
                        const uint16_t u0 = __half_as_ushort(__float2half_rn(a0 * sigmoid_gate_v3(gv.x)));
                        const uint16_t u1 = __half_as_ushort(__float2half_rn(a1 * sigmoid_gate_v3(gv.y)));
                        uint16_t* const op = o16_base + (size_t) h * HD + d_abs;
                        op[0] = u0;
                        op[1] = u1;
                    } else {
                        *reinterpret_cast<float2*>(attn_row + (size_t) h * HD + d_abs) = make_float2(a0, a1);
                    }
                }
                __syncwarp();
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

template <bool GATE, bool ROT_OUT, bool OZAKI = true, bool POW2_PAGE = false>
bool launch_q4_f16tc_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                          const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf = nullptr,
                          uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static_assert(!ROT_OUT || GATE, "ROT_OUT requires GATE");
    if constexpr (G != 8) {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) st;
        (void) qf; (void) o16; (void) ld16;
        return false;
    } else {
        using SmemT = typename SmemQ4F16TcSelect<OZAKI, POW2_PAGE>::Type;
        static_assert(sizeof(SmemT) <= 33024, "q4_f16tc dyn_smem must fit 3 CTAs/SM on sm_86 and sm_89");
        if (n_q < q4_pa_fp16_tc_min_nq()) return false;
        if ((((uintptr_t) q | (uintptr_t) pools.k_q4 | (uintptr_t) pools.v_q4) & 15u) != 0)
            return false;
        if constexpr (GATE) {
            if (qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
            if constexpr (!ROT_OUT) {
                if (((uintptr_t) qf & 7u) != 0) return false;
            }
        } else {
            if (attn == nullptr || (((uintptr_t) attn) & 15u) != 0) return false;
        }
        static std::atomic<int> ready[64]{};   // 0 unknown, 1 ok (binaryVersion >= 80), -1 unavailable
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            cudaGetLastError();
            return false;
        }
        int st_dev = ready[dev].load(std::memory_order_relaxed);
        if (st_dev == 0) {
            cudaFuncAttributes fa{};
            const int bytes = (int) sizeof(SmemT);
            bool ok = cudaFuncGetAttributes(&fa, prompt_attn_q4_f16tc_kernel<GATE, ROT_OUT, OZAKI, POW2_PAGE>) == cudaSuccess &&
                      fa.binaryVersion >= 80 &&
                      cudaFuncSetAttribute(prompt_attn_q4_f16tc_kernel<GATE, ROT_OUT, OZAKI, POW2_PAGE>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
            if (ok) {
                cudaFuncSetAttribute(prompt_attn_q4_f16tc_kernel<GATE, ROT_OUT, OZAKI, POW2_PAGE>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            cudaGetLastError();
            st_dev = ok ? 1 : -1;
            ready[dev].store(st_dev, std::memory_order_relaxed);
        }
        if (st_dev < 0) return false;
        const int bytes = (int) sizeof(SmemT);
        const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
        constexpr int64_t MAX_Q = 65535LL * V3_WARPS;
        for (int64_t q0 = 0; q0 < n_q; q0 += MAX_Q) {
            const int64_t nb = n_q - q0 < MAX_Q ? n_q - q0 : MAX_Q;
            const unsigned gx = (unsigned) ((nb + V3_WARPS - 1) / V3_WARPS);
            prompt_attn_q4_f16tc_kernel<GATE, ROT_OUT, OZAKI, POW2_PAGE><<<dim3(gx, (unsigned) s.n_head_kv), V3_THREADS, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                GATE ? (qf + q0 * s.n_head * 2 * HD) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch%s (q4 f16tc): %s\n", GATE ? "_gated" : "", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
}

template <bool GATE, bool ROT_OUT, bool OZAKI = true>
bool launch_q4_f16tc(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                     const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf = nullptr,
                     uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    if (qsa_prompt_attn_pow2_enabled() && s.page_size > 0 && (s.page_size & (s.page_size - 1)) == 0) {
        return launch_q4_f16tc_impl<GATE, ROT_OUT, OZAKI, true>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
    }
    return launch_q4_f16tc_impl<GATE, ROT_OUT, OZAKI, false>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
}

#if !defined(__HIPCC__)
#ifdef STRATA_AGX_EXT
// ---- Q4-IMMA-v4 (Q4_0 KV, G == 8, HD == 256, sm_80+, opt-in STRATA_QWEN4_QSA_PA_IMMA=1, default=0) ----
// Breaks prompt_attn_q4_f16tc_kernel's INS=3800 ALU/LDS.U8 wall via:
//   - 32-cell chunk (CH2=32, 2x fewer softmax rescales than V3_BLOCK=16), 4 warps/CTA (64 dims/warp)
//   - Double-buffered cp.async.ca raw[2][32][9] (9,216 B) + single shared unpacked kv[4][32][64] (8,192 B)
//     for 24,048 B SMEM/CTA (<= 24 KiB -> fits 3-4 CTAs/SM on both sm_86 and sm_89; __launch_bounds__(128, 3))
//   - 3-instr SWAR direct Q4_0 -> signed int8 ((nibble + 0x78) ^ 0x80) with 0-way swz_p2t layout
//   - Transposed Q*K^T (K[16x32] x Q[32x8] via ldmatrix.x4 + split3 24-bit Q: 12 IMMA.16832/warp/chunk)
//   - Free-Half 24-bit split3 P*V (p_hi in rows 0..7, p_lo in rows 8..15, p_m in 2nd us IMMA, 0-way LDS.32 V + e_flip + tr4x4:
//     16 IMMA.16832/warp/chunk, exact signed Q4_0 dv support, ~1.5e-6 rel_rms FP32-exact accuracy)
//   - Supports ungated FP32, gated FP16, and gated + 4-warp-parallel fwht256 rotated FP16 epilogues.
constexpr int Q4V4_G = 8;
struct SmemQ4ImmaV4 {
    union {
        struct {
            __align__(16) uint4 raw[2][CH2][Q4TC_ROW_U4];   // 2 * 32 * 144 =  9,216 B (slot 0=K, slot 1=V)
            __align__(16) int8_t kv[4][CH2][64];            // 4 * 32 * 64  =  8,192 B (shared K/V, swz_p2t)
            __align__(16) float sc[4][2][CH2];              // 4 * 2 * 32*4 =  1,024 B (2 scales/warp, float4-ready)
            __align__(16) float part[4][Q4V4_G][CH2 + 1];   // 4 * 8 * 33*4 =  4,224 B
            __align__(16) float p[Q4V4_G][CH2];             // 8 * 32 * 4   =  1,024 B (XOR-swizzled float4)
            long long row[CH2];                             // 32 * 8       =    256 B
            float alpha[Q4V4_G];                            // 8 * 4        =     32 B
            float lsum[Q4V4_G];                             // 8 * 4        =     32 B
            float mrow[Q4V4_G];                             // 8 * 4        =     32 B
            uint32_t valid_mask[2];                         // 8 B (per-chunk bitmask: cell < n && page >= 0)
        } main;
        __align__(16) float ep[Q4V4_G][HD];                 // 8 * 256 * 4  =  8,192 B (epilogue / ROT_OUT)
    };
};
static_assert(sizeof(SmemQ4ImmaV4) <= 24576, "SmemQ4ImmaV4 must stay <= 24 KiB for 3-4 CTAs/SM on sm_86 and sm_89");

[[maybe_unused]] inline bool q4_pa_is_sm86_dev() {
    static std::atomic<int> cached[64]{};   // 0 unknown, 1 sm_86, -1 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    int st = cached[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        cudaGetLastError();
        st = (ok && major == 8 && minor == 6) ? 1 : -1;
        cached[dev].store(st, std::memory_order_release);
    }
    return st > 0;
}

[[maybe_unused]] inline bool q4_pa_imma_v4_enabled() {
    const char* q4 = std::getenv("STRATA_Q4_OPT");
    if (q4 != nullptr && q4[0] == '0') return false;
    // Disabled on sm_86 (Ampere RTX 3090): triggers #879 non-finite logits; sm_89+ unaffected.
    if (q4_pa_is_sm86_dev()) return false;
    const char* v = std::getenv("STRATA_QWEN4_QSA_PA_IMMA");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Direct 4-nibble Q4_0 -> signed int8x4 (nibble - 8 in [-8, 7]) in 3 SASS ops (zero inter-byte carry/borrow).
[[maybe_unused]] __device__ __forceinline__ uint32_t q4_lo_to_s8x4(uint32_t q) {
    return ((q & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}
[[maybe_unused]] __device__ __forceinline__ uint32_t q4_hi_to_s8x4(uint32_t q) {
    return (((q >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}
// Clamped 24-bit split3: X = clamp(rint(x * 65536), -8323072, 8323072) = h*65536 + l*256 + m (h,l in s8, m in u8).
[[maybe_unused]] __device__ __forceinline__ void split3_clamped_v4(float x, int& h, int& l, int& m) {
    int X = __float2int_rn(x * 65536.0f);
    if (X > 8323072) X = 8323072;
    else if (X < -8323072) X = -8323072;
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);
    l = r >> 8;
    m = r & 255;
}

template <bool GATE, bool ROT_OUT, bool POW2_PAGE = false>
__global__ void __launch_bounds__(THREADS, 3)
prompt_attn_q4_imma_v4_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                              const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                              float* __restrict__ attn, int cap, const float* __restrict__ qf,
                              uint16_t* __restrict__ o16, int64_t ld16) {
    static_assert(!ROT_OUT || GATE, "ROT_OUT requires GATE");
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        SmemQ4ImmaV4& S = *reinterpret_cast<SmemQ4ImmaV4*>(smem_raw);
        const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
        const int n_head = n_kv_heads * G;
        const float* const q_row = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        const int32_t* const id_row = ids + (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;
        if (t < G) {
            S.main.mrow[t] = -INFINITY;
            S.main.lsum[t] = 0.0f;
            S.main.alpha[t] = 0.0f;
        }

        // Quantize this warp's 64 dims (two 32-dim blocks ks=0..1) of all G=8 query heads into 24-bit split3 B-fragments.
        uint32_t qb[3][2][2];
        float qinv0[2], qinv1[2];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const float4 v0 = *reinterpret_cast<const float4*>(q_row + (size_t) gid * HD + dim0 + ks * 32 + tig * 4);
            const float4 v1 = *reinterpret_cast<const float4*>(q_row + (size_t) gid * HD + dim0 + ks * 32 + 16 + tig * 4);
            float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float up = mx > 1e-35f ? 127.0f / mx : 0.0f;
            const float qinv_h = mx > 1e-35f ? mx * (1.0f / 127.0f) : 0.0f;
            qinv0[ks] = __shfl_sync(0xffffffffu, qinv_h, (2 * tig) << 2);
            qinv1[ks] = __shfl_sync(0xffffffffu, qinv_h, (2 * tig + 1) << 2);
            const float xf[2][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w}};
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int hh[4], ll[4], mm[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) split3_clamped_v4(xf[kh][e] * up, hh[e], ll[e], mm[e]);
                qb[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                qb[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                qb[2][ks][kh] = pack4(mm[0], mm[1], mm[2], mm[3]);
            }
        }

        const int n_chunks = (n + CH2 - 1) / CH2;
        const bool pow2_pg = POW2_PAGE ? true : ((page_size & (page_size - 1)) == 0);
        const int pg_shift = __ffs(page_size) - 1;
        const int pg_mask = page_size - 1;
        auto cell_of = [&](int c) -> int { return c < n ? __ldg(id_row + c) : -1; };
        auto row_of = [&](int cell) -> long long {
            if (cell < 0) return -1;
            int pg_idx, pg_off;
            if constexpr (POW2_PAGE) {
                pg_idx = cell >> pg_shift;
                pg_off = cell & pg_mask;
            } else {
                pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
                pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
            }
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if constexpr (POW2_PAGE) {
                return page >= 0 ? (((page * n_kv_heads + kvh) << pg_shift) + pg_off) : -1;
            } else {
                return page >= 0 ? (page * n_kv_heads + kvh) * page_size + pg_off : -1;
            }
        };

        const uint32_t raw_base0 = (uint32_t) __cvta_generic_to_shared(&S.main.raw[0][0][0]);
        const uint32_t raw_base1 = (uint32_t) __cvta_generic_to_shared(&S.main.raw[1][0][0]);
        auto issue_raw = [&](const uint8_t* pool, int slot) {
            const uint32_t dst_slot = (slot == 0) ? raw_base0 : raw_base1;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int i = t + j * THREADS;
                if (i < CH2 * Q4TC_ROW_U4) {
                    const int cell = i / Q4TC_ROW_U4, pc = i % Q4TC_ROW_U4;
                    const long long rr = S.main.row[cell];
                    const bool ok = rr >= 0;
                    const size_t off = ok ? (size_t) rr * Q4TC_ROW_BYTES + (size_t) pc * 16 : 0;
                    cp_async16_ca(dst_slot + (uint32_t) (cell * Q4TC_ROW_BYTES + pc * 16), pool + off, ok);
                }
            }
        };

        // 0-way aligned unpack of 2 block_q4_0 (36 B = 9 u32) per lane into swz_p2t S.main.kv[warp] + S.main.sc[warp].
        const uint32_t kv_base = (uint32_t) __cvta_generic_to_shared(&S.main.kv[warp][0][0]);
        auto unpack_raw = [&](int slot) {
            const uint32_t* const rrow = reinterpret_cast<const uint32_t*>(&S.main.raw[slot][lane][0]);
            uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8;
            if (warp == 0) {
                const uint4 a = *reinterpret_cast<const uint4*>(rrow + 0);
                const uint4 b = *reinterpret_cast<const uint4*>(rrow + 4);
                u0 = a.x; u1 = a.y; u2 = a.z; u3 = a.w;
                u4 = b.x; u5 = b.y; u6 = b.z; u7 = b.w;
                u8 = rrow[8];
            } else if (warp == 1) {
                u0 = rrow[9];
                const uint2 a = *reinterpret_cast<const uint2*>(rrow + 10);
                const uint4 b = *reinterpret_cast<const uint4*>(rrow + 12);
                const uint2 c = *reinterpret_cast<const uint2*>(rrow + 16);
                u1 = a.x; u2 = a.y; u3 = b.x; u4 = b.y; u5 = b.z; u6 = b.w; u7 = c.x; u8 = c.y;
            } else if (warp == 2) {
                const uint2 a = *reinterpret_cast<const uint2*>(rrow + 18);
                const uint4 b = *reinterpret_cast<const uint4*>(rrow + 20);
                const uint2 c = *reinterpret_cast<const uint2*>(rrow + 24);
                u0 = a.x; u1 = a.y; u2 = b.x; u3 = b.y; u4 = b.z; u5 = b.w; u6 = c.x; u7 = c.y;
                u8 = rrow[26];
            } else {
                u0 = rrow[27];
                const uint4 a = *reinterpret_cast<const uint4*>(rrow + 28);
                const uint4 b = *reinterpret_cast<const uint4*>(rrow + 32);
                u1 = a.x; u2 = a.y; u3 = a.z; u4 = a.w;
                u5 = b.x; u6 = b.y; u7 = b.z; u8 = b.w;
            }
            S.main.sc[warp][0][lane] = __half2float(__ushort_as_half((uint16_t) (u0 & 0xFFFFu)));
            S.main.sc[warp][1][lane] = __half2float(__ushort_as_half((uint16_t) (u4 >> 16)));
            const uint32_t q0 = __byte_perm(u0, u1, 0x5432);
            const uint32_t q1 = __byte_perm(u1, u2, 0x5432);
            const uint32_t q2 = __byte_perm(u2, u3, 0x5432);
            const uint32_t q3 = __byte_perm(u3, u4, 0x5432);
            int8_t* const dst_kv = &S.main.kv[warp][0][0];
            *reinterpret_cast<uint4*>(dst_kv + swz_p2t(lane, 0)) =
                make_uint4(q4_lo_to_s8x4(q0), q4_lo_to_s8x4(q1), q4_lo_to_s8x4(q2), q4_lo_to_s8x4(q3));
            *reinterpret_cast<uint4*>(dst_kv + swz_p2t(lane, 1)) =
                make_uint4(q4_hi_to_s8x4(q0), q4_hi_to_s8x4(q1), q4_hi_to_s8x4(q2), q4_hi_to_s8x4(q3));
            *reinterpret_cast<uint4*>(dst_kv + swz_p2t(lane, 2)) =
                make_uint4(q4_lo_to_s8x4(u5), q4_lo_to_s8x4(u6), q4_lo_to_s8x4(u7), q4_lo_to_s8x4(u8));
            *reinterpret_cast<uint4*>(dst_kv + swz_p2t(lane, 3)) =
                make_uint4(q4_hi_to_s8x4(u5), q4_hi_to_s8x4(u6), q4_hi_to_s8x4(u7), q4_hi_to_s8x4(u8));
        };

        long long r_nxt = -1;
        int cell_nn = -1;
        if (n_chunks > 0) {
            if (warp == 0) {
                const long long r0 = row_of(cell_of(lane));
                S.main.row[lane] = r0;
                const uint32_t vm0 = __ballot_sync(0xffffffffu, r0 >= 0);
                if (lane == 0) S.main.valid_mask[0] = vm0;
                r_nxt = (n_chunks > 1) ? row_of(cell_of(CH2 + lane)) : -1;
                cell_nn = (n_chunks > 2) ? cell_of(2 * CH2 + lane) : -1;
            }
            __syncthreads();
            issue_raw(p.k_q4, 0);
            cp_async_commit();
            issue_raw(p.v_q4, 1);
            cp_async_commit();
            cp_async_wait1();
            __syncthreads();
            unpack_raw(0);
            if (n_chunks > 1 && warp == 0) {
                S.main.row[lane] = r_nxt;
                const uint32_t vm1 = __ballot_sync(0xffffffffu, r_nxt >= 0);
                if (lane == 0) S.main.valid_mask[1] = vm1;
            }
            __syncthreads();
            if (n_chunks > 1) {
                issue_raw(p.k_q4, 0);
                cp_async_commit();
            }
        } else {
            __syncthreads();
        }

        float acc[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
        const int8_t* const V = &S.main.kv[warp][0][0];
        const int matrix = lane >> 3, mrow = lane & 7;
        const int e_flip = gid >> 2;
        const int v_boff = (gid & 3) * 4;

        for (int ci = 0; ci < n_chunks; ++ci) {
            const bool more = (ci + 1) < n_chunks;
            const bool more2 = (ci + 2) < n_chunks;
            const uint32_t cur_vm = S.main.valid_mask[ci & 1];

            // 1. Transposed Q*K^T: K [16 cells x 32 dims] (ldmatrix.x4) x Q [32 dims x 8 heads] -> 12 IMMA.16832/warp (24-bit split3)!
            const int h0 = 2 * tig, h1 = h0 + 1;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cell0 = nt * 16 + gid, cell1 = cell0 + 8;
                float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int sh[4] = {0, 0, 0, 0}, slo[4] = {0, 0, 0, 0}, sm[4] = {0, 0, 0, 0};
                    uint32_t ka[4];
                    const int k_row = nt * 16 + (matrix & 1) * 8 + mrow;
                    const int k_c16 = ks * 2 + (matrix >> 1);
                    ldmatrix_x4_v3(ka, kv_base + swz_p2t(k_row, k_c16));
                    imma16832(sh, ka, qb[0][ks]);
                    imma16832(slo, ka, qb[1][ks]);
                    imma16832_su(sm, ka, qb[2][ks]);
                    const float s0 = S.main.sc[warp][ks][cell0];
                    const float s1 = S.main.sc[warp][ks][cell1];
                    const float q0s0 = qinv0[ks] * s0, q1s0 = qinv1[ks] * s0;
                    const float q0s1 = qinv0[ks] * s1, q1s1 = qinv1[ks] * s1;
                    sum0 = fmaf(join3(sh[0], slo[0], sm[0]), q0s0, sum0);
                    sum1 = fmaf(join3(sh[1], slo[1], sm[1]), q1s0, sum1);
                    sum2 = fmaf(join3(sh[2], slo[2], sm[2]), q0s1, sum2);
                    sum3 = fmaf(join3(sh[3], slo[3], sm[3]), q1s1, sum3);
                }
                S.main.part[warp][h0][cell0] = sum0;
                S.main.part[warp][h1][cell0] = sum1;
                S.main.part[warp][h0][cell1] = sum2;
                S.main.part[warp][h1][cell1] = sum3;
            }

            if (more) cp_async_wait1();
            else cp_async_wait0();
            __syncthreads();   // S.main.part ready, V(ci) in raw[1], S.main.kv free

            // 2. Unpack V(ci) into S.main.kv[warp] + Online Softmax in parallel (disjoint SMEM regions).
            unpack_raw(1);
            if (t < G * 8) {
                const int r = t >> 3, sub = t & 7;
                float x[4], mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    const bool valid = ((cur_vm >> c) & 1u) != 0u;
                    x[j] = valid ? (((S.main.part[0][r][c] + S.main.part[1][r][c]) + S.main.part[2][r][c]) +
                                    S.main.part[3][r][c]) * scale_log2
                                 : -INFINITY;
                    mx = fmaxf(mx, x[j]);
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.main.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                float ev[4], sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ev[j] = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                    sum += ev[j];
                }
                const int col4 = sub ^ ((r & 1) << 2);
                *reinterpret_cast<float4*>(&S.main.p[r][col4 * 4]) = make_float4(ev[0], ev[1], ev[2], ev[3]);
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                __syncwarp();
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.main.alpha[r] = a;
                    S.main.lsum[r] = fmaf(S.main.lsum[r], a, sum);
                    S.main.mrow[r] = m_new;
                }
            }
            __syncthreads();   // V(ci) ready in S.main.kv, raw[1] free, S.main.p/alpha ready

            if (more) {
                issue_raw(p.v_q4, 1);
                cp_async_commit();
            }

            // 3. P*V: Free-Half 24-bit split3 P (hi in rows 0..7, lo in rows 8..15, m in 2nd us IMMA) x 0-way LDS.32 V -> 16 IMMA.16832/warp!
            const float a0 = S.main.alpha[gid];
#pragma unroll
            for (int vb = 0; vb < 2; ++vb) {
                float a[2][4];
                float mx = 0.0f;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int col4 = (kh * 4 + tig) ^ ((gid & 1) << 2);
                    const float4 pv4 = *reinterpret_cast<const float4*>(&S.main.p[gid][col4 * 4]);
                    const float4 sv4 = *reinterpret_cast<const float4*>(&S.main.sc[warp][vb][kh * 16 + tig * 4]);
                    a[kh][0] = pv4.x * sv4.x;
                    a[kh][1] = pv4.y * sv4.y;
                    a[kh][2] = pv4.z * sv4.z;
                    a[kh][3] = pv4.w * sv4.w;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a[kh][0]), fabsf(a[kh][1])),
                                         fmaxf(fabsf(a[kh][2]), fabsf(a[kh][3]))));
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float up = mx > 1e-35f ? 127.0f / mx : 0.0f;
                const float pinv = mx > 1e-35f ? mx * (1.0f / 127.0f) : 0.0f;
                uint32_t pa0[4], pa1[4];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3_clamped_v4(a[kh][e] * up, hh[e], ll[e], mm[e]);
                    pa0[kh * 2 + 0] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa0[kh * 2 + 1] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa1[kh * 2 + 0] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    pa1[kh * 2 + 1] = 0u;
                }
                const int c16 = vb * 2 + e_flip;
                uint32_t bv[2][4];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cb = kh * 16 + tig * 4;
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(V + swz_p2t(cb + (0 ^ e_flip), c16) + v_boff);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(V + swz_p2t(cb + (1 ^ e_flip), c16) + v_boff);
                    const uint32_t w2 = *reinterpret_cast<const uint32_t*>(V + swz_p2t(cb + (2 ^ e_flip), c16) + v_boff);
                    const uint32_t w3 = *reinterpret_cast<const uint32_t*>(V + swz_p2t(cb + (3 ^ e_flip), c16) + v_boff);
                    const uint32_t v0 = e_flip ? w1 : w0;
                    const uint32_t v1 = e_flip ? w0 : w1;
                    const uint32_t v2 = e_flip ? w3 : w2;
                    const uint32_t v3 = e_flip ? w2 : w3;
                    tr4x4(v0, v1, v2, v3, &bv[kh][0]);
                }
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    int chl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][jj], bv[1][jj]};
                    imma16832(chl, pa0, b);
                    imma16832_us(cm, pa1, b);
                    acc[vb * 4 + jj][0] = fmaf(acc[vb * 4 + jj][0], a0, join3(chl[0], chl[2], cm[0]) * pinv);
                    acc[vb * 4 + jj][1] = fmaf(acc[vb * 4 + jj][1], a0, join3(chl[1], chl[3], cm[1]) * pinv);
                }
            }

            if (more) {
                cp_async_wait1();
                if (warp == 0) {
                    r_nxt = more2 ? row_of(cell_nn) : -1;
                    cell_nn = (ci + 3 < n_chunks) ? cell_of((ci + 3) * CH2 + lane) : -1;
                }
                __syncthreads();   // P*V done, issue_raw(V(ci+1)) read S.main.row, K(ci+1) arrived in raw[0]
                unpack_raw(0);
                if (more2 && warp == 0) {
                    S.main.row[lane] = r_nxt;
                    const uint32_t vm_n = __ballot_sync(0xffffffffu, r_nxt >= 0);
                    if (lane == 0) S.main.valid_mask[(ci + 2) & 1] = vm_n;
                }
                __syncthreads();   // K(ci+1) unpacked -> raw[0] free, S.main.row updated for ci+2
                if (more2) {
                    issue_raw(p.k_q4, 0);
                    cp_async_commit();
                }
            }
        }

        const float l0 = S.main.lsum[gid];
        const float i0 = l0 > 0.0f ? rcp_exact_v3(l0) : 0.0f;
        float* const attn_row = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
        const float* const qf_base = GATE ? (qf + (size_t) qi * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD) + HD) : nullptr;
        uint16_t* const o16_base = GATE ? (o16 + (size_t) qi * ld16 + (size_t) kvh * G * HD) : nullptr;

        if constexpr (GATE && ROT_OUT) {
            __syncthreads();   // all warps read S.main.lsum before aliasing S.ep over S.main
#pragma unroll
            for (int vb = 0; vb < 2; ++vb) {
                const int base = dim0 + vb * 32 + 8 * tig;
                *reinterpret_cast<float4*>(&S.ep[gid][base]) =
                    make_float4(acc[vb * 4 + 0][0] * i0, acc[vb * 4 + 1][0] * i0,
                                acc[vb * 4 + 2][0] * i0, acc[vb * 4 + 3][0] * i0);
                *reinterpret_cast<float4*>(&S.ep[gid][base + 4]) =
                    make_float4(acc[vb * 4 + 0][1] * i0, acc[vb * 4 + 1][1] * i0,
                                acc[vb * 4 + 2][1] * i0, acc[vb * 4 + 3][1] * i0);
            }
            __syncthreads();
            // 4 warps split G=8 heads (2 heads per warp) for parallel in-register fwht256 + sigmoid gate.
#pragma unroll 1
            for (int hh = 0; hh < 2; ++hh) {
                const int h = warp * 2 + hh;
                float reg[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    reg[i] = S.ep[h][i * 32 + lane] * (1.0f / 16.0f);
                }
#pragma unroll
                for (int b = 1; b < 32; b <<= 1) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float v = reg[j], v2 = __shfl_xor_sync(0xffffffffu, v, b, 32);
                        reg[j] = (lane & b) == 0 ? v + v2 : v2 - v;
                    }
                }
#pragma unroll
                for (int b = 32; b < 256; b <<= 1) {
                    const int stp = b / 32;
#pragma unroll
                    for (int j = 0; j < 8; j += 2 * stp) {
#pragma unroll
                        for (int k = 0; k < stp; ++k) {
                            const float x = reg[j + k], y = reg[j + k + stp];
                            reg[j + k] = x + y;
                            reg[j + k + stp] = x - y;
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = i * 32 + lane;
                    const float g = qf_base[(size_t) h * (2 * HD) + d];
                    o16_base[(size_t) h * HD + d] = __half_as_ushort(__float2half_rn(reg[i] * sigmoid_gate_v3(g)));
                }
            }
        } else if constexpr (GATE) {
            __syncthreads();   // all warps read S.main.lsum before aliasing S.ep over S.main
#pragma unroll
            for (int vb = 0; vb < 2; ++vb) {
                const int base = dim0 + vb * 32 + 8 * tig;
                *reinterpret_cast<float4*>(&S.ep[gid][base]) =
                    make_float4(acc[vb * 4 + 0][0] * i0, acc[vb * 4 + 1][0] * i0,
                                acc[vb * 4 + 2][0] * i0, acc[vb * 4 + 3][0] * i0);
                *reinterpret_cast<float4*>(&S.ep[gid][base + 4]) =
                    make_float4(acc[vb * 4 + 0][1] * i0, acc[vb * 4 + 1][1] * i0,
                                acc[vb * 4 + 2][1] * i0, acc[vb * 4 + 3][1] * i0);
            }
            __syncwarp();
            const int d_abs = dim0 + 2 * lane;
#pragma unroll 1
            for (int h = 0; h < G; ++h) {
                const float a0_e = S.ep[h][d_abs];
                const float a1_e = S.ep[h][d_abs + 1];
                const float2 gv = *reinterpret_cast<const float2*>(qf_base + (size_t) h * (2 * HD) + d_abs);
                const uint16_t u0 = __half_as_ushort(__float2half_rn(a0_e * sigmoid_gate_v3(gv.x)));
                const uint16_t u1 = __half_as_ushort(__float2half_rn(a1_e * sigmoid_gate_v3(gv.y)));
                uint16_t* const op = o16_base + (size_t) h * HD + d_abs;
                op[0] = u0;
                op[1] = u1;
            }
        } else {
#pragma unroll
            for (int vb = 0; vb < 2; ++vb) {
                const int base = dim0 + vb * 32 + 8 * tig;
                *reinterpret_cast<float4*>(attn_row + (size_t) gid * HD + base) =
                    make_float4(acc[vb * 4 + 0][0] * i0, acc[vb * 4 + 1][0] * i0,
                                acc[vb * 4 + 2][0] * i0, acc[vb * 4 + 3][0] * i0);
                *reinterpret_cast<float4*>(attn_row + (size_t) gid * HD + base + 4) =
                    make_float4(acc[vb * 4 + 0][1] * i0, acc[vb * 4 + 1][1] * i0,
                                acc[vb * 4 + 2][1] * i0, acc[vb * 4 + 3][1] * i0);
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

template <bool GATE, bool ROT_OUT, bool POW2_PAGE = false>
bool launch_q4_imma_v4_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                            int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                            const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static_assert(!ROT_OUT || GATE, "ROT_OUT requires GATE");
    if constexpr (G != 8) {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) st;
        (void) qf; (void) o16; (void) ld16;
        return false;
    } else {
        if (s.page_size <= 0 || (((uintptr_t) q | (uintptr_t) pools.k_q4 | (uintptr_t) pools.v_q4) & 15u) != 0) return false;
        if constexpr (GATE) {
            if (qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
            if constexpr (!ROT_OUT) {
                if (((uintptr_t) qf & 7u) != 0) return false;
            }
        } else {
            if (attn == nullptr || (((uintptr_t) attn) & 15u) != 0) return false;
        }
        static std::atomic<int> ready[64]{};   // 0 unknown, 1 ok (binaryVersion >= 80), -1 unavailable
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            cudaGetLastError();
            return false;
        }
        const int bytes = (int) sizeof(SmemQ4ImmaV4);
        int st_dev = ready[dev].load(std::memory_order_acquire);
        if (st_dev == 0) {
            strata::core::ScopedCaptureRelaxed capture_guard;
            cudaFuncAttributes fa{};
            bool ok = cudaFuncGetAttributes(&fa, prompt_attn_q4_imma_v4_kernel<GATE, ROT_OUT, POW2_PAGE>) == cudaSuccess &&
                      fa.binaryVersion >= 80 &&
                      cudaFuncSetAttribute(prompt_attn_q4_imma_v4_kernel<GATE, ROT_OUT, POW2_PAGE>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
            if (ok) {
                cudaFuncSetAttribute(prompt_attn_q4_imma_v4_kernel<GATE, ROT_OUT, POW2_PAGE>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            cudaGetLastError();
            st_dev = ok ? 1 : -1;
            ready[dev].store(st_dev, std::memory_order_release);
        }
        if (st_dev < 0) return false;
        const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
        for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
            const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
            prompt_attn_q4_imma_v4_kernel<GATE, ROT_OUT, POW2_PAGE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
                GATE ? (qf + q0 * s.n_head * 2 * HD) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch%s (q4 imma v4): %s\n", GATE ? "_gated" : "", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
}

template <bool GATE, bool ROT_OUT>
bool launch_q4_imma_v4(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf = nullptr,
                       uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    if (s.page_size > 0 && (s.page_size & (s.page_size - 1)) == 0) {
        return launch_q4_imma_v4_impl<GATE, ROT_OUT, true>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
    }
    return launch_q4_imma_v4_impl<GATE, ROT_OUT, false>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
}
#endif  // STRATA_Q4_OPT
#endif  // !__HIPCC__

template <int KV_MODE, bool PF = false, bool GATE = false, bool ROT_OUT = false>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
            const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE, PF>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE, PF, GATE, ROT_OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE, PF, GATE, ROT_OUT><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
            GATE ? (qf + q0 * s.n_head * 2 * HD) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


// PR #600: compiled only into the experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON), the one build that runs on a
// Volta card; the ready-made engine has none of it (no extra kernels to load, the same code as before).


}  // namespace

void qsa_prompt_attn_set_q4_imma(int on) {
    g_pa_q4_imma = on < 0 ? -1 : (on ? 1 : 0);
}

bool qsa_prompt_attn_batch_gated_agx(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                     const int32_t* steps, int64_t cap, const QsaShapes& s, const float* qf,
                                     uint16_t* o16, int64_t ld16, int64_t n_q, void* stream,
                                     bool* out_bf16, bool rot_out) {
    if (out_bf16 != nullptr) *out_bf16 = false;
    if (n_q <= 0 || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
    if (s.head_dim != HD || s.n_head != s.n_head_kv * G) return false;
    if (pools.k_q4 == nullptr || pools.v_q4 == nullptr || pools.page_table == nullptr) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    if constexpr (G == 8) {
        if (q4_pa_imma_v4_enabled()) {
            if (rot_out ? launch_q4_imma_v4<true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16)
                        : launch_q4_imma_v4<true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16))
                return true;
        }
        if (q4_pa_f16tc_fast_enabled() && n_q >= q4_pa_fp16_tc_min_nq()) {
            if (rot_out ? launch_q4_f16tc<true, true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16)
                        : launch_q4_f16tc<true, false, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16))
                return true;
        }
        if (q4_pa_fp16_tc_enabled() && n_q >= q4_pa_fp16_tc_min_nq()) {
            if (rot_out ? launch_q4_f16tc<true, true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16)
                        : launch_q4_f16tc<true, false, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16))
                return true;
        }
    }
    if (strata::agx::decode_env::qsa_prompt_attn_shared_kv()) {
        return rot_out ? launch<4, true, true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16)
                       : launch<4, true, true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16);
    }
    return rot_out ? launch<4, false, true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16)
                   : launch<4, false, true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16);
}

bool qsa_prompt_attn_batch_agx(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0 || s.head_dim != HD || s.n_head != s.n_head_kv * G) return false;
    if (pools.k_q4 == nullptr || pools.v_q4 == nullptr || pools.page_table == nullptr) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    if (agx_pa_q4_imma_on() && launch_q4v3(q, pools, ids, steps, cap, s, attn, n_q, st)) {
        return true;
    }
    if constexpr (G == 8) {
        if (q4_pa_imma_v4_enabled() && launch_q4_imma_v4<false, false>(q, pools, ids, steps, cap, s, attn, n_q, st))
            return true;
        if (q4_pa_f16tc_fast_enabled() && n_q >= q4_pa_fp16_tc_min_nq() &&
            launch_q4_f16tc<false, false, false>(q, pools, ids, steps, cap, s, attn, n_q, st))
            return true;
        if (q4_pa_fp16_tc_enabled() && n_q >= q4_pa_fp16_tc_min_nq() &&
            launch_q4_f16tc<false, false, true>(q, pools, ids, steps, cap, s, attn, n_q, st))
            return true;
    }
    if (strata::agx::decode_env::qsa_prompt_attn_shared_kv()) {
        return launch<4, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    return launch<4>(q, pools, ids, steps, cap, s, attn, n_q, st);
}

}  // namespace strata::kernels

namespace strata::agx {

bool qsa_prompt_attn_try_batch(const float* q, const kernels::QsaAttnPools& pools, const int32_t* ids,
                               const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, float* attn,
                               int64_t n_q, void* stream) {
    if (!kernels::agx_pa_any_flag_on()) return false;
    if (pools.k_q4 == nullptr || pools.v_q4 == nullptr) return false;
    const int split_min = kernels::agx_pa_split_kv_min_blocks();
    if (split_min > 0 && n_q > 0 && n_q < split_min) return false;
    return kernels::qsa_prompt_attn_batch_agx(q, pools, ids, steps, cap, s, attn, n_q, stream);
}

bool qsa_prompt_attn_try_batch_gated(const float* q, const kernels::QsaAttnPools& pools, const int32_t* ids,
                                     const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, const float* qf,
                                     uint16_t* o16, int64_t ld16, int64_t n_q, void* stream, bool* out_bf16,
                                     bool rot_out) {
    if (!kernels::agx_pa_any_flag_on()) return false;
    if (pools.k_q4 == nullptr || pools.v_q4 == nullptr) return false;
    // Refuse fused rot_out gate epilogue on sm_86 (#879 non-finite logits repro); sm_89+ unaffected.
    if (rot_out && kernels::q4_pa_is_sm86_dev()) return false;
    const int split_min = kernels::agx_pa_split_kv_min_blocks();
    if (split_min > 0 && n_q > 0 && n_q < split_min) return false;
    return kernels::qsa_prompt_attn_batch_gated_agx(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, stream, out_bf16, rot_out);
}

}  // namespace strata::agx

#endif  // STRATA_AGX_EXT
