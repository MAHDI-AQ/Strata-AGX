// engine/src/agx/cuda/moe_prefill_dm16_agx.cu - Lane A E4M3_ASYNC + DM16 MoE prefill sidecar (C-02).
//
// Strictly sm_89+ gated (Ada Lovelace+). Uses K_W_SCALE=64.0f prescale + NaN-preserving FP16 DM16 clamp.
// Standalone -rdc=false CUDA sidecar TU (0 new __global__ kernels in upstream moe_fused_iq.cu).
// Strictly gated behind STRATA_AGX_EXT (q4_lite only -> flash_next 0-byte / 0-symbol diff)
// and runtime opt-in flags (default 0). 100% CUDA 12.4 legal (PTX <= 8.4), 0 register spills.

#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)

#include "strata/agx/dispatch_prefill.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/quant/types.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::agx::prefill {
namespace {

using strata::prefill::fused::NativeGeom;
using strata::prefill::fused::WideBatch;
using strata::prefill::fused::kBatchRoom;
using strata::prefill::fused::kTileRows;
using strata::prefill::fused::kMoeEmbd;
using strata::prefill::fused::kMoeFF;
using strata::prefill::fused::kMoeGuRows;
using strata::prefill::fused::act_bytes;

#ifndef STRATA_Q4_OPT
#define STRATA_Q4_OPT 1
#define _STRATA_AGX_UNDEF_Q4_OPT 1
#endif
constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww, int nt = THREADS) { return nt / 32 / ww * 16; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
// Turing: 2 (its copies are plain loads, so depth buys nothing, and 4 does not fit its 64 KB of shared memory)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int ASTAGES_DEV = 2;
constexpr bool T75_DEV = true;    // the Q2_0 stage epilogue in native_kernel: fewer instructions, its sums in another order
#else
constexpr int ASTAGES_DEV = ASTAGES;
constexpr bool T75_DEV = false;
#endif
constexpr int GU_ROWS_K = kMoeEmbd, D_ROWS_K = kMoeFF;   // K of gate/up (n_embd) and of down (n_ff): the compiled geometry's (2560 and 640 for Flash-Next)
// The K-quant DOWNS of UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS (a Q4_K or Q5_K gate/up with a Q5_K or Q6_K down) on the fused tensor-core kernels of this copy (STRATA_PF_FUSED_KQD, native_supported,
// experts_native).  A K-quant down row is walked in 256-value super-blocks, so K of the down (n_ff) must be a multiple of 256: the q4_lite geometry (Qwen4-35B-A3B, n_ff 512).  Flash-Next's
// 640 is not (its UD-Q4_K_XL has Q5_1 / Q8_0 downs: the pairs above), and the Qwen3.6 copy of this file (STRATA_FUSED_GEO_N_EMBD set by moe_fused_iq_q36.cu) has its own dispatch for the same
// pairs (native_supported_ext), so both keep the code they had: this is false there and every line it guards is discarded at compile time.
#if !defined(STRATA_FUSED_GEO_N_EMBD)
constexpr bool kKqDownGeo = D_ROWS_K % 256 == 0;
#else
constexpr bool kKqDownGeo = false;
#endif
constexpr bool kKqDownDefault = false;   // STRATA_PF_FUSED_KQD unset, any card: off; compute capability 12.0, 8.9 and 8.6 (measured, phaseA-tests/notes-q4-bw.md) take it on top of this (dev_info)
// the weight rows of a product: gate/up 2 n_ff (1280), down n_embd (2560)
constexpr int GU_ROWS_N = kMoeGuRows, D_ROWS_N = kMoeEmbd;
constexpr int H_ROW_BYTES = D_ROWS_K / 64 * AB;   // bytes of a row of H in the int8 activation layout (800 for Flash-Next)
static_assert(GU_ROWS_K % 256 == 0 && D_ROWS_K % 64 == 0, "the native expert kernels: K of gate/up is whole 256-value super-blocks, K of down whole 64-value stages");

// the formats (ggml type ids)
static_assert((int) strata::quant::Type::IQ2_XXS == strata::prefill::fused_tile::kTypeIq2Xxs && (int) strata::quant::Type::IQ2_XS == strata::prefill::fused_tile::kTypeIq2Xs &&
              (int) strata::quant::Type::IQ2_S == strata::prefill::fused_tile::kTypeIq2S && (int) strata::quant::Type::IQ3_XXS == strata::prefill::fused_tile::kTypeIq3Xxs &&
              (int) strata::quant::Type::IQ3_S == strata::prefill::fused_tile::kTypeIq3S && (int) strata::quant::Type::IQ4_XS == strata::prefill::fused_tile::kTypeIq4Xs,
              "fused_tile_rule.hpp's default_gate_format uses ggml's type ids");
static_assert((int) strata::quant::Type::Q5_1 == strata::prefill::fused_tile::kTypeQ5_1 && (int) strata::quant::Type::Q8_0 == strata::prefill::fused_tile::kTypeQ8_0 && (int) strata::quant::Type::Q4_K == strata::prefill::fused_tile::kTypeQ4K &&
              (int) strata::quant::Type::Q5_K == strata::prefill::fused_tile::kTypeQ5K && (int) strata::quant::Type::Q6_K == strata::prefill::fused_tile::kTypeQ6K,
              "fused_tile_rule.hpp's wide_pair and kq_flash_kind use ggml's type ids");
constexpr int T_IQ2_XXS = (int) strata::quant::Type::IQ2_XXS, T_IQ2_XS = (int) strata::quant::Type::IQ2_XS, T_IQ2_S = (int) strata::quant::Type::IQ2_S,
              T_IQ3_XXS = (int) strata::quant::Type::IQ3_XXS, T_IQ3_S = (int) strata::quant::Type::IQ3_S, T_IQ4_XS = (int) strata::quant::Type::IQ4_XS,
              T_IQ4_NL = (int) strata::quant::Type::IQ4_NL, T_IQ1_M = (int) strata::quant::Type::IQ1_M, T_Q2_0 = (int) strata::quant::Type::Q2_0,
              // Aurora (opt-in, HIP gfx11 only): Unsloth UD-Q4_K_XL's experts - gate/up Q4_K (one layer Q5_K), down Q5_1
              // (five layers Q8_0).  Their weights are w = d_w q + m_w (a minimum), so a sub-block's dot is
              //   sum w x = d_x (d_w sum q a + m_w sum a):
              // the activation blocks carry sum a per 32 values in their eight spare bytes (quant_act_nat_kernel and
              // the H epilogue write it for every path; no other format reads it)
              T_Q4_K = (int) strata::quant::Type::Q4_K, T_Q5_K = (int) strata::quant::Type::Q5_K, T_Q5_0 = (int) strata::quant::Type::Q5_0, T_Q5_1 = (int) strata::quant::Type::Q5_1, T_Q8_0 = (int) strata::quant::Type::Q8_0,
              // CUDA opt-in (STRATA_PF_FUSED_Q6K=1): UD-Q6_K_XL's gate/up (47 layers; UD-Q5_K_XL's one Q6_K layer): w = d sc (q - 32), an
              // int8 scale per 16 values, no minimum
              T_Q6_K = (int) strata::quant::Type::Q6_K,
              // CUDA opt-in (STRATA_PF_FUSED_TQ=1): the Gyro trellis types (agentionai's ids, cmake/strata_ggml_tq_overlay.cmake; the pinned
              // ggml.h has no enumerators for them): 128 weights a block, {fp16 d; qs}; Gyro-M TQ2_T, Gyro-S TQK6 gate/up + TQK7 down
              T_TQ2_T = 144, T_TQK6 = 145, T_TQK7 = 146,
              // NVFP4 (ModelOpt's packs): 64-value blocks {4 UE4M3 scales, 32 bytes of E2M1 codes}, one block a stage.  Its int8 weights are the E2M1 values
              // doubled (kvalues_fp4: 0, 1, 2, 3, 4, 6, 8, 12 with signs), one scale d_ue4m3 / 2 per 16 values (the per-16 path); the per-expert weight_scale_2
              // values (s_gate, s_up, s_down: the blob's 16-byte tail) go on the FP32 products in the epilogues
              T_NVFP4 = (int) strata::quant::Type::NVFP4;
// These signed codebooks have no additive minimum. Down uses the same per-16
// or per-32 decoder and activation scales as gate/up, four stages per block.
__host__ __device__ constexpr bool iq_down_format(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S;
}
// Turing (sm_75, STRATA_PF_FUSED_SM75): the i-quant gate/up formats and the IQ4_NL down that have a set-up instance of native_kernel there, one bit each (DevInfo::t75_set; a down's bits are
// 8 up).  The kernels are the same source as sm_80+'s (the Turing MMAs are m8n8k16, mma32 / mma16 below); the block gets 64 KB of shared memory there, so a format is set up only if its
// instance fits (setup_ww), and its 64-row (WW 4) instance only if that fits too (t75_w4).  kT75Formats is the list of formats taken on Turing (a commit adds one format at a time).
__host__ __device__ constexpr int t75_slot(int t) {
    return t == T_IQ2_XXS ? 0 : t == T_IQ2_XS ? 1 : t == T_IQ2_S ? 2 : t == T_IQ3_XXS ? 3 : t == T_IQ3_S ? 4 : t == T_IQ4_XS ? 5 : t == T_IQ4_NL ? 6 : -1;
}
__host__ __device__ constexpr unsigned t75_bit(int t, bool gu) { return t75_slot(t) < 0 ? 0u : 1u << (t75_slot(t) + (gu ? 0 : 8)); }
constexpr unsigned kT75Formats = t75_bit(T_IQ3_S, true) | t75_bit(T_IQ4_NL, false) | t75_bit(T_IQ2_S, true) | t75_bit(T_IQ3_XXS, true) | t75_bit(T_IQ4_XS, true) |
                                 t75_bit(T_IQ2_XXS, true) | t75_bit(T_IQ2_XS, true);
// the trellis types: 128-value blocks (32 steps of 4 weights), two 32-value sub-blocks a 64-value stage
__host__ __device__ constexpr bool is_tq(int t) { return t == T_TQ2_T || t == T_TQK6 || t == T_TQK7; }
__host__ __device__ constexpr int tq_k(int t) { return t == T_TQK6 ? 6 : t == T_TQK7 ? 7 : 8; }
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_iq1_m) == 56 && sizeof(block_q2_0) == 18 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q5_0) == 22 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 &&
              sizeof(block_q6_K) == 210 && sizeof(block_nvfp4) == 36,
              "the block layouts this file decodes");

// block bytes, scale per 16 values, codebook bytes in shared memory
__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ1_M ? 56 : t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q5_0 ? 22 : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34
         : t == T_Q6_K ? 210 : t == T_NVFP4 ? 36 : t == T_TQ2_T ? 34 : t == T_TQK6 ? 26 : t == T_TQK7 ? 30 : 18;
}
// the formats with a minimum (w = d q + m), and the raw words a sub-block's load stage holds
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1; }
__host__ __device__ constexpr int raw_words(int t) {
    return t == T_Q4_K ? 10 : t == T_Q5_K ? 18 : t == T_Q5_0 ? 6 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9 : t == T_Q6_K ? 18 : t == T_TQ2_T ? 4 : 5;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ1_M || t == T_IQ2_XS || t == T_IQ2_S || t == T_Q6_K || t == T_NVFP4; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : is_tq(t) ? 2048 * 2 : 0;   // (the trellis types: the int8 codebook tq_lut_i8, 2,048 points of two int8)
}
// ---- weight staging (CUDA sm_80+): the 512-thread 128-row instances of the formats below copy each weight row's slot into shared memory with 16-byte
// cp.async (a ring of two slots, issued two slots ahead) instead of every decode thread reading it from global memory in 2- and 4-byte loads; the decode
// then runs the same load_unit on the shared-memory address, so the bits are the same.  It is chosen per instance at compile time, only where it was measured
// faster (RTX A4000, one layer: +10..+16% for these pairs); every other instance keeps its code and its shared memory unchanged.
// A slot is the bytes of SPB stages (64 values of K each) of a row: a 256-value block for the gate/up i-quants, two stages of 32-value blocks (four blocks) for IQ4_NL / Q5_0 / Q8_0 on either side,
// and for the Q6_K gate/up half a super-block gathered from three windows (ql, qh, scales + d).  The GGUF blocks are only 2-byte aligned, so a slot is copied as the 16-byte chunks of the aligned
// window around it (SW_CHUNKS of them).
constexpr int kSwAst = 3;               // the staged instances' activation stages (the ring needs SPB >= AST - 1; 4 stages would not fit the ring beside it)
constexpr size_t kSmemOptIn = 101376;   // 99 KB: the opt-in shared memory a block gets on sm_86 / sm_89 / sm_120 / sm_121
__host__ __device__ constexpr bool sw_on(int t, bool gu) {
#if defined(__HIPCC__)
    (void) t; (void) gu;
    return false;
#else
    // (the K-quant downs: Q5_K / Q6_K rows of 256-value super-blocks, i.e. a K that is a multiple of 256 - Qwen3.6's n_ff 512; the Flash-Next geometry (640) has none; the K-quant gate/up Q4_K / Q5_K:
    // their K is the model width, 2,560 / 2,048 = 10 / 8 super-blocks)
    return gu ? (t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS || t == T_Q8_0 || t == T_Q6_K || t == T_Q4_K || t == T_Q5_K)
              : (t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0 || ((t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS) && D_ROWS_K % 256 == 0));
#endif
}
__host__ __device__ constexpr bool sw_inst(int t, bool gu, int ww, int nt, bool f16) { return sw_on(t, gu) && ww == 2 && nt == THREADS && !f16; }
// the 32-value-block formats (two blocks a 64-value stage), gate/up (Q8_0) or down
__host__ __device__ constexpr bool sw_b32(int t) { return t == T_IQ4_NL || t == T_Q5_0 || t == T_Q8_0; }
// the gate/up formats whose block spans 256 values (the kernel's GU256: one block per four stages)
// (a K-quant down with K a multiple of 256 walks its super-blocks the same way: Q5_K / Q6_K)
__host__ __device__ constexpr bool sw_gu256(int t, bool gu) {
    return (gu || ((t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS) && D_ROWS_K % 256 == 0)) && t != T_Q2_0 && t != T_Q8_0 && t != T_NVFP4 && !is_tq(t);
}
// stages a slot: a whole 256-value block (gate/up i-quants), else two (four 32-value blocks; the Q6_K gate/up and the Q5_K / Q6_K downs: half a super-block)
__host__ __device__ constexpr int sw_spb(int t, bool gu) { return sw_gu256(t, gu) && t != T_Q6_K && t != T_Q5_K ? 4 : 2; }
__host__ __device__ constexpr int sw_slot_bytes(int t, bool gu) { return sw_gu256(t, gu) ? block_bytes(t) : sw_spb(t, gu) * 2 * block_bytes(t); }   // (Q6_K: unused, its slot is three windows)
// 16-byte chunks of a row's slot: the aligned window is at most slot + 14 bytes; Q6_K: ql 64 B (5) + qh 32 B (3) + scales and d, at most 18 B (2);
// Q5_K (down only): qs 64 B (5) + qh 32 B (3) + d, dmin and the 12 scale bytes 16 B (2)
__host__ __device__ constexpr int sw_chunks(int t, bool gu) { return (t == T_Q6_K || t == T_Q5_K) ? 10 : (sw_slot_bytes(t, gu) + 14 + 15) / 16; }
constexpr int WLDH = 144;               // F16: bytes per decoded weight row of a stage: 64 halves + 16 (ldmatrix rows apart)
// shared memory of an instance.  `astages` is the device's depth (host_astages()); a staged instance takes kSwAst instead and adds its ring, sized for ITS side
// (gu) only: a failed shared-memory set-up makes dev_info() drop every fused kernel
__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int astages, int nt, bool f16, bool gu) {
    const bool sw = sw_inst(t, gu, ww, nt, f16) && astages == ASTAGES;
    return (size_t) 2 * weight_rows(ww) * (f16 ? WLDH : WLD + 16) + (size_t) (sw ? kSwAst : astages) * tile_rows(ww, nt) * AB +
           (size_t) tile_rows(ww, nt) * 4 + grid_bytes(t) + (sw ? (size_t) 2 * weight_rows(ww) * 16 * sw_chunks(t, gu) : 0);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// d = MAGIC + A (16 x 32 s8, row) * B (32 x 8 s8, col): the int32 dot with the magic bias already added (the C
// operand), so as_float(d) - 1.5 * 2^23 is the dot as a float
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
// the same at m16n8k16 (A 16 x 16, B 16 x 8)
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// F16 (STRATA_PF_FUSED_F16): d += A (16 x 16 f16, row) * B (16 x 8 f16, col), FP32 accumulators in place
__device__ __forceinline__ void mma16h(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// four int8 (bytes 0-3) times a scale as two half2: lo = bytes 0, 1, hi = bytes 2, 3.  The flipped sign bit makes
// x + 128 the mantissa of 1024 (exact), minus 1152 is x, then one packed multiply.
__device__ __forceinline__ void i8x4_h2(uint32_t w, __half2 sc, uint32_t& lo, uint32_t& hi) {
    const uint32_t c = w ^ 0x80808080u;
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const uint32_t l = __byte_perm(c, 0x64646464u, 0x4140), h = __byte_perm(c, 0x64646464u, 0x4342);
    const __half2 lv = __hmul2(__hsub2(*(const __half2*) &l, m), sc), hv = __hmul2(__hsub2(*(const __half2*) &h, m), sc);
    lo = *(const uint32_t*) &lv;
    hi = *(const uint32_t*) &hv;
}
// four 8 x 16-byte matrices, row addresses from lanes 0-7, 8-15, 16-23, 24-31: lane (g, t) gets bytes 4t..4t+3 of row g
// of each - an mma fragment
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Turing (STRATA_PF_FUSED_SM75): plain copies instead of cp.async (the same bytes; the barriers around them stay), and
// the s8 MMAs as m8n8k16 - m16n8k32 is four (rows g / g + 8 by k 0-15 / 16-31), m16n8k16 two (rows g / g + 8), each
// pair starting from MAGIC.  The int32 sums are exact in any order: the same d as the sm_80 instructions.
__device__ __forceinline__ void cp16(void* dst, const void* src) { *(uint4*) dst = __ldg((const uint4*) src); }
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void mma8_s8(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma8_s8_c(int& d0, int& d1, uint32_t a, uint32_t b, int c) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c));
}
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8_c(d[0], d[1], a[0], b0, MAGIC);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8_c(d[2], d[3], a[1], b0, MAGIC);
    mma8_s8(d[2], d[3], a[3], b1);
}
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    mma8_s8_c(d[0], d[1], a0, b0, MAGIC);
    mma8_s8_c(d[2], d[3], a1, b0, MAGIC);
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// F16 (STRATA_PF_FUSED_F16) is sm_80+ only (dev_info stops before the NT = 256 setup on Turing): stubs so that its
// native_kernel instantiations compile here
__device__ __forceinline__ void mma16h(float (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) { __trap(); }
__device__ __forceinline__ void i8x4_h2(uint32_t, __half2, uint32_t&, uint32_t&) { __trap(); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
#endif
#if defined(__HIPCC__)
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
#endif

constexpr int kDownEpBytes = 1152;
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
    else return nullptr;
}
template <int WW, int NB, bool HAS_SCALE, bool DM16 = false>
__device__ __forceinline__ void down_epilogue_coalesced(uint8_t* __restrict__ smem_base, float* __restrict__ dm,
                                                        const float (&acc)[4][NB][4], int row0, int nrows, int rbase,
                                                        float scale) {
    const int ep_tid = threadIdx.x;
    const int ep_lane = ep_tid & 31;
    const int ep_warp = ep_tid >> 5;
    const int ep_g = ep_lane >> 2;
    const int ep_tig = ep_lane & 3;
    const int ep_wf = ep_warp % WW;
    const int ep_nb0 = 16 * (ep_warp / WW);
    const bool ep_on1 = ep_nb0 + 8 < nrows;
    float* ep32 = reinterpret_cast<float*>(smem_base + ep_warp * kDownEpBytes);
    const int col_base = rbase + 64 * ep_wf;
    const int c_lane = ep_lane & 7;
    const int r_off = ep_lane >> 3;
#pragma unroll
    for (int n = 0; n < NB; ++n) {
        if (n == 0 || (n == 1 ? ep_on1 : (ep_nb0 + 8 * n < nrows))) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float v = acc[2 * p + ii][n][q];
                        if constexpr (HAS_SCALE) v *= scale;
                        ep32[(2 * ep_tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + ep_g] = v;
                    }
                }
                __syncwarp();
                const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int lr = r_off + 4 * rh;
                    const int r = ep_nb0 + 8 * n + lr;
                    if (r < nrows) {
                        const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                        if constexpr (DM16) {
                            const __half2 lo = __floats2half2_rn(v4.x, v4.y);
                            const __half2 hi = __floats2half2_rn(v4.z, v4.w);
                            uint2 pk;
                            pk.x = *reinterpret_cast<const uint32_t*>(&lo);
                            pk.y = *reinterpret_cast<const uint32_t*>(&hi);
                            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col) = pk;
                        } else {
                            *reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col) = v4;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}
#include "strata/agx/cuda/moe_prefill_load_unit_agx.cuh"
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
constexpr int T_Q2_K = (int) strata::quant::Type::Q2_K;
constexpr int T_Q3_K = (int) strata::quant::Type::Q3_K;
static_assert(sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110, "K-scalar FP8 MoE block sizes");
__host__ __device__ constexpr bool q4_kscalar_fp8_type(int t) {
    return t == T_Q2_K || t == T_Q3_K || t == T_Q2_0 || t == T_Q4_K || t == T_Q5_K;
}
__host__ __device__ constexpr int q4_f16a_block_bytes(int t) {
    return t == T_Q2_K ? 84 : t == T_Q3_K ? 110 : block_bytes(t);
}
#else
__host__ __device__ constexpr bool q4_kscalar_fp8_type(int) { return false; }
__host__ __device__ constexpr int q4_f16a_block_bytes(int t) { return block_bytes(t); }
#endif
// Prescale signed IQ + K-scalar weights by K_W_SCALE=64.0f before E4M3 conversion so realistic
// small super-scales (d ~ 5e-4..2e-3) stay in E4M3's full-mantissa normal range.
// Strictly excludes T_IQ1_M (whose super-scale d is applied in FP32 on the MMA accumulator).
__host__ __device__ constexpr bool q4_fp8_w_prescale(int t) {
    return q4_kscalar_fp8_type(t) || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
// Aligned 16 B slab reader with blob-edge guard: never casts a 2-byte-aligned block pointer
// (odd 110 B Q3_K or 18 B Q2_0 blocks) to uint32_t*/uint4* and never reads past row_end.
__device__ __forceinline__ uint4 q4_ld16_aligned_guarded(const uint8_t* __restrict__ sp,
                                                         const uint8_t* __restrict__ lo_valid,
                                                         const uint8_t* __restrict__ row_end) {
    if (sp + 16 <= row_end) {
        return __ldg(reinterpret_cast<const uint4*>(sp));
    }
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    const uint8_t* p0 = sp + 0;
    if (p0 >= lo_valid && p0 + 2 <= row_end) w0 |= ld16(p0);
    if (p0 + 2 >= lo_valid && p0 + 4 <= row_end) w0 |= (ld16(p0 + 2) << 16);
    const uint8_t* p1 = sp + 4;
    if (p1 >= lo_valid && p1 + 2 <= row_end) w1 |= ld16(p1);
    if (p1 + 2 >= lo_valid && p1 + 4 <= row_end) w1 |= (ld16(p1 + 2) << 16);
    const uint8_t* p2 = sp + 8;
    if (p2 >= lo_valid && p2 + 2 <= row_end) w2 |= ld16(p2);
    if (p2 + 2 >= lo_valid && p2 + 4 <= row_end) w2 |= (ld16(p2 + 2) << 16);
    const uint8_t* p3 = sp + 12;
    if (p3 >= lo_valid && p3 + 2 <= row_end) w3 |= ld16(p3);
    if (p3 + 2 >= lo_valid && p3 + 4 <= row_end) w3 |= (ld16(p3 + 2) << 16);
    return make_uint4(w0, w1, w2, w3);
}

// Read 16 consecutive bytes (4 uint32_t words) from 2-byte-aligned p (p + 16 <= row_end)
// via aligned 16 B slabs + __funnelshift_r (0 dynamic indexing, 0 local memory).
__device__ __forceinline__ void q4_ld4_slab16(const uint8_t* __restrict__ p,
                                              const uint8_t* __restrict__ row_end,
                                              uint32_t (&out)[4]) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t off = (uint32_t) (addr & 15u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(addr & ~(uintptr_t) 15u);
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(base));
    if (off == 0u) {
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        return;
    }
    const uint4 v1 = q4_ld16_aligned_guarded(base + 16, p, row_end);
    uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w;
    uint32_t r4 = v1.x, r5 = v1.y, r6 = v1.z, r7 = v1.w;
    const uint32_t w0 = off >> 2;
    if (w0 & 2u) { r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; }
    if (w0 & 1u) { r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; }
    if (off & 2u) {
        out[0] = __funnelshift_r(r0, r1, 16);
        out[1] = __funnelshift_r(r1, r2, 16);
        out[2] = __funnelshift_r(r2, r3, 16);
        out[3] = __funnelshift_r(r3, r4, 16);
    } else {
        out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
    }
}

// Read 4 consecutive bytes (1 uint32_t word) from 2-byte-aligned p (p + 4 <= row_end)
// via aligned 16 B slab(s) + __funnelshift_r (0 dynamic indexing, 0 local memory).
__device__ __forceinline__ uint32_t q4_ld1_slab16(const uint8_t* __restrict__ p,
                                                  const uint8_t* __restrict__ row_end) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t off = (uint32_t) (addr & 15u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(addr & ~(uintptr_t) 15u);
    const uint4 v0 = q4_ld16_aligned_guarded(base, p, row_end);
    if (off == 14u) {
        const uint4 v1 = q4_ld16_aligned_guarded(base + 16, p, row_end);
        return __funnelshift_r(v0.w, v1.x, 16);
    }
    uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w;
    const uint32_t w0 = off >> 2;
    if (w0 & 2u) { r0 = r2; r1 = r3; }
    if (w0 & 1u) { r0 = r1; r1 = r2; }
    return (off & 2u) ? __funnelshift_r(r0, r1, 16) : r0;
}

__device__ __forceinline__ uint32_t q4_q2_byte_to_prmt_sel(uint32_t b) {
    const uint32_t t0 = (b & 0x0Fu) | ((b & 0xF0u) << 4);
    return (t0 & 0x0303u) | ((t0 & 0x0C0Cu) << 2);
}

// Exact integer weight decoder for K-scalar formats (Q2_K, Q3_K, Q2_0, Q4_K, Q5_K) into SMEM wt (int8) + ws (FP32):
//   - Q2_K: q * sc in [0..45] (exact int8, 1x IMUL/4 weights) + ws = {d, pack_u16(m0,m1), -dmin, pack_u16(m2,m3)}
//   - Q2_0: (q - 1) in {-1, 0, +1, +2} (exact int8, 1x PRMT/4 weights) + ws[0] = d
//   - Q3_K: q in {-4..+3} (exact int8, zero (-4)*(-32)=+128 overflow!) + ws[0..3] = d * sc6 per 16-elem sub-block
//   - Q4_K/Q5_K: q in [0..15]/[0..31] (exact int8) + ws[2*uj+0] = d*sc, ws[2*uj+1] = -dmin*mn
template <int WT, int HALF>
__device__ __forceinline__ void q4_kscalar_i8_put_half(const uint8_t* __restrict__ bp,
                                                       const uint8_t* __restrict__ row_end,
                                                       int ib, int ur, int uj,
                                                       uint8_t* __restrict__ wt_buf,
                                                       float* __restrict__ ws_buf,
                                                       int wt_off0) {
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (WT == T_Q2_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const uint32_t sc_b = (uint32_t) bp[2 * ib + HALF];
        const uint32_t sc = sc_b & 0xFu;
        const uint32_t mn = sc_b >> 4;
        uint32_t qw[4];
        q4_ld4_slab16(bp + 16 + 32 * n + 16 * HALF, row_end, qw);
#pragma unroll
        for (int k = 0; k < 4; ++k) qw[k] = ((qw[k] >> shift) & 0x03030303u) * sc;
        out_v = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        uint16_t* ws_m = reinterpret_cast<uint16_t*>(ws_buf + ur * 4 + (uj == 0 ? 1 : 3));
        ws_m[HALF] = (uint16_t) mn;
        if constexpr (HALF == 0) {
            if (uj == 0) ws_buf[ur * 4 + 0] = half_at(ld16(bp + 80));
            else ws_buf[ur * 4 + 2] = -half_at(ld16(bp + 82));
        }
    } else if constexpr (WT == T_Q2_0) {
        constexpr uint32_t kQ20Lut = 0x020100FFu;  // {-1, 0, +1, +2} as int8
        const uint32_t q4b = q4_ld1_slab16(bp + 2 + 8 * ib + 4 * HALF, row_end);
        out_v = make_uint4(
            __byte_perm(kQ20Lut, 0u, q4_q2_byte_to_prmt_sel(q4b & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q4_q2_byte_to_prmt_sel((q4b >> 8) & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q4_q2_byte_to_prmt_sel((q4b >> 16) & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q4_q2_byte_to_prmt_sel(q4b >> 24)));
        if constexpr (HALF == 0) {
            if (uj == 0) ws_buf[ur * 4 + 0] = half_at(ld16(bp));
        }
    } else if constexpr (WT == T_Q3_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const int is = 2 * ib + HALF;
        const uint32_t lo4 = ((uint32_t) bp[96 + (is & 7)] >> (4 * (is >> 3))) & 0xFu;
        const uint32_t hi2 = ((uint32_t) bp[104 + (is & 3)] >> (2 * (is >> 2))) & 3u;
        const int sc6 = (int) (lo4 | (hi2 << 4)) - 32;
        ws_buf[ur * 4 + 2 * uj + HALF] = half_at(ld16(bp + 108)) * (float) sc6;
        uint32_t qw[4], hm[4];
        q4_ld4_slab16(bp + 32 + 32 * n + 16 * HALF, row_end, qw);
        q4_ld4_slab16(bp + 16 * HALF, row_end, hm);
        uint32_t e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = ((qw[k] >> shift) & 0x03030303u) | (((hm[k] >> ib) & 0x01010101u) << 2);
            // Map unsigned c in [0..7] -> signed (c - 4) in [-4..+3] across all 4 bytes with zero carry.
            e[k] = (c + 0x7C7C7C7Cu) ^ 0x80808080u;
        }
        out_v = make_uint4(e[0], e[1], e[2], e[3]);
    } else if constexpr (WT == T_Q4_K || WT == T_Q5_K) {
        constexpr int QS_OFF = (WT == T_Q4_K) ? 16 : 48;
        const int j64 = ib >> 1;
        const int hi_sh = 4 * (ib & 1);
        if constexpr (HALF == 0) {
            uint32_t sc, mn;
            if (ib < 4) {
                sc = bp[4 + ib] & 63u;
                mn = bp[8 + ib] & 63u;
            } else {
                sc = (bp[8 + ib] & 0xFu) | ((bp[ib] >> 6) << 4);
                mn = (bp[8 + ib] >> 4) | ((bp[4 + ib] >> 6) << 4);
            }
            ws_buf[ur * 4 + 2 * uj + 0] = half_at(ld16(bp)) * (float) sc;
            ws_buf[ur * 4 + 2 * uj + 1] = -(half_at(ld16(bp + 2)) * (float) mn);
        }
        uint32_t qw[4];
        q4_ld4_slab16(bp + QS_OFF + 32 * j64 + 16 * HALF, row_end, qw);
        if constexpr (WT == T_Q5_K) {
            uint32_t hw[4];
            q4_ld4_slab16(bp + 16 + 16 * HALF, row_end, hw);
            out_v = make_uint4(
                ((qw[0] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[0] >> ib) & 0x01010101u) << 4),
                ((qw[1] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[1] >> ib) & 0x01010101u) << 4),
                ((qw[2] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[2] >> ib) & 0x01010101u) << 4),
                ((qw[3] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[3] >> ib) & 0x01010101u) << 4));
        } else {
            out_v = make_uint4(
                (qw[0] >> hi_sh) & 0x0F0F0F0Fu,
                (qw[1] >> hi_sh) & 0x0F0F0F0Fu,
                (qw[2] >> hi_sh) & 0x0F0F0F0Fu,
                (qw[3] >> hi_sh) & 0x0F0F0F0Fu);
        }
    }
    *reinterpret_cast<uint4*>(wt_buf + (HALF == 0 ? wt_off0 : (wt_off0 ^ 16))) = out_v;
}
#endif
#endif



__host__ __device__ constexpr bool q4_iq_type_ok_agx(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S ||
           t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ1_M;
}
__host__ inline int agx_query_cc(int& out_dev) noexcept {
    int dev = -1, maj = 0, mn = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    out_dev = dev;
    return strata::cc_of(maj, mn);
}
__host__ inline Tables make_tables_agx(const void* scratch, int n_expert) noexcept {
    return tables(const_cast<void*>(scratch), n_expert);
}

static thread_local const void* tl_x16 = nullptr;
static thread_local size_t tl_h_bytes = 0;
static thread_local int64_t tl_n_tok = 0;
static thread_local void* tl_stream = nullptr;

static inline bool q4_pf_moe_preempt_active() noexcept { return flags().moe_preempt_nonpersistent; }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma32_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t q4_i8x4_f32_e4m3x4(uint32_t w, float sc) {
    const float f0 = (float) (int8_t) (w & 0xFFu) * sc;
    const float f1 = (float) (int8_t) ((w >> 8) & 0xFFu) * sc;
    const float f2 = (float) (int8_t) ((w >> 16) & 0xFFu) * sc;
    const float f3 = (float) (int8_t) (w >> 24) * sc;
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(f3), "f"(f2));
    return (uint32_t) lo16 | ((uint32_t) hi16 << 16);
}
__device__ __forceinline__ uint2 q4_f16x8_e4m3x8(uint4 v) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    uint16_t c0, c1, c2, c3;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c0) : "f"(f0.y * 0.5f), "f"(f0.x * 0.5f));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c1) : "f"(f1.y * 0.5f), "f"(f1.x * 0.5f));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c2) : "f"(f2.y * 0.5f), "f"(f2.x * 0.5f));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c3) : "f"(f3.y * 0.5f), "f"(f3.x * 0.5f));
    return make_uint2((uint32_t) c0 | ((uint32_t) c1 << 16), (uint32_t) c2 | ((uint32_t) c3 << 16));
}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
__device__ __forceinline__ uint32_t q4_u8x4_affine_e4m3x4(uint32_t u4, float sc, float neg_m) {
    // u4 holds 4 unsigned codes in [0..31]; converts exact (float)u via 2^23 trick without folding -m into -2^23*sc.
    constexpr float kBias = 8388608.0f;
    const float f0 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7650u)) - kBias, sc, neg_m);
    const float f1 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7651u)) - kBias, sc, neg_m);
    const float f2 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7652u)) - kBias, sc, neg_m);
    const float f3 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7653u)) - kBias, sc, neg_m);
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(f3), "f"(f2));
    return (uint32_t) lo16 | ((uint32_t) hi16 << 16);
}

// Register-LUT PRMT converter for GSQ-RCO K-scalar formats (Q2_K, Q3_K, Q2_0, Q4_K, Q5_K):
// Pre-scales weights by exact K_W_SCALE = 64.0f (2^6) to keep |w| in [2^-12, 7.0] in full-precision
// normal E4M3 with satfinite saturation (never 0x7f NaN), undone by exact * 0.015625f (1/64) in epilogue.
template <int WT, int HALF>
__device__ __forceinline__ uint4 q4_kscalar_e4m3_half(const uint8_t* __restrict__ bp,
                                                      const uint8_t* __restrict__ row_end,
                                                      int ib) {
    constexpr float K_W_SCALE = 64.0f;
    if constexpr (WT == T_Q2_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const uint32_t sc_b = (uint32_t) bp[2 * ib + HALF];
        const float d = half_at(ld16(bp + 80));
        const float dmin = half_at(ld16(bp + 82));
        const float S_j = (K_W_SCALE * d) * (float) (sc_b & 0xFu);
        const float M_j = (K_W_SCALE * dmin) * (float) (sc_b >> 4);
        uint16_t lo16, hi16;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(S_j - M_j), "f"(-M_j));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(fmaf(3.0f, S_j, -M_j)), "f"(fmaf(2.0f, S_j, -M_j)));
        const uint32_t lut4 = (uint32_t) lo16 | ((uint32_t) hi16 << 16);
        uint32_t qw[4];
        q4_ld4_slab16(bp + 16 + 32 * n + 16 * HALF, row_end, qw);
        uint32_t e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = (qw[k] >> shift) & 0x03030303u;
            const uint32_t sel = __byte_perm(c | (c >> 4), 0u, 0x4420u);
            e[k] = __byte_perm(lut4, 0u, sel);
        }
        return make_uint4(e[0], e[1], e[2], e[3]);
    } else if constexpr (WT == T_Q2_0) {
        // PrismML Q2_0: (q - 1) * d -> {-1, 0, +1, +2} * d (NOT q - 2).
        const float S = K_W_SCALE * half_at(ld16(bp));
        uint16_t lo16, hi16;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(0.0f), "f"(-S));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(2.0f * S), "f"(S));
        const uint32_t lut4 = (uint32_t) lo16 | ((uint32_t) hi16 << 16);
        const uint32_t q4b = q4_ld1_slab16(bp + 2 + 8 * ib + 4 * HALF, row_end);
        return make_uint4(__byte_perm(lut4, 0u, q4_q2_byte_to_prmt_sel(q4b & 0xFFu)),
                          __byte_perm(lut4, 0u, q4_q2_byte_to_prmt_sel((q4b >> 8) & 0xFFu)),
                          __byte_perm(lut4, 0u, q4_q2_byte_to_prmt_sel((q4b >> 16) & 0xFFu)),
                          __byte_perm(lut4, 0u, q4_q2_byte_to_prmt_sel(q4b >> 24)));
    } else if constexpr (WT == T_Q3_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const int is = 2 * ib + HALF;
        const uint32_t lo4 = ((uint32_t) bp[96 + (is & 7)] >> (4 * (is >> 3))) & 0xFu;
        const uint32_t hi2 = ((uint32_t) bp[104 + (is & 3)] >> (2 * (is >> 2))) & 3u;
        const int sc6 = (int) (lo4 | (hi2 << 4)) - 32;
        const float S_j = (K_W_SCALE * half_at(ld16(bp + 108))) * (float) sc6;
        uint16_t h01, h23, m4_pad;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h01) : "f"(S_j), "f"(0.0f));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h23) : "f"(3.0f * S_j), "f"(2.0f * S_j));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(m4_pad) : "f"(0.0f), "f"(-4.0f * S_j));
        const uint32_t lut_hi = (uint32_t) h01 | ((uint32_t) h23 << 16);
        const uint32_t lut_lo = __byte_perm(lut_hi, (uint32_t) m4_pad, 0x1234u) ^ 0x80808000u;
        uint32_t qw[4], hm[4];
        q4_ld4_slab16(bp + 32 + 32 * n + 16 * HALF, row_end, qw);
        q4_ld4_slab16(bp + 16 * HALF, row_end, hm);
        uint32_t e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = ((qw[k] >> shift) & 0x03030303u) | (((hm[k] >> ib) & 0x01010101u) << 2);
            const uint32_t sel = __byte_perm(c | (c >> 4), 0u, 0x4420u);
            e[k] = __byte_perm(lut_lo, lut_hi, sel);
        }
        return make_uint4(e[0], e[1], e[2], e[3]);
    } else if constexpr (WT == T_Q4_K || WT == T_Q5_K) {
        constexpr int QS_OFF = (WT == T_Q4_K) ? 16 : 48;
        const int j64 = ib >> 1;
        const int hi_sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) {
            sc = bp[4 + ib] & 63u;
            mn = bp[8 + ib] & 63u;
        } else {
            sc = (bp[8 + ib] & 0xFu) | ((bp[ib] >> 6) << 4);
            mn = (bp[8 + ib] >> 4) | ((bp[4 + ib] >> 6) << 4);
        }
        const float S_j = (K_W_SCALE * half_at(ld16(bp))) * (float) sc;
        const float neg_M_j = -((K_W_SCALE * half_at(ld16(bp + 2))) * (float) mn);
        uint32_t qw[4];
        q4_ld4_slab16(bp + QS_OFF + 32 * j64 + 16 * HALF, row_end, qw);
        if constexpr (WT == T_Q5_K) {
            uint32_t hw[4];
            q4_ld4_slab16(bp + 16 + 16 * HALF, row_end, hw);
            return make_uint4(
                q4_u8x4_affine_e4m3x4(((qw[0] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[0] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4(((qw[1] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[1] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4(((qw[2] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[2] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4(((qw[3] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[3] >> ib) & 0x01010101u) << 4), S_j, neg_M_j));
        } else {
            return make_uint4(
                q4_u8x4_affine_e4m3x4((qw[0] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4((qw[1] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4((qw[2] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4((qw[3] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j));
        }
    } else {
        return make_uint4(0u, 0u, 0u, 0u);
    }
}
#endif

__host__ __device__ constexpr size_t q4_f16a_i8tc_async_smem_bytes(int t) {
    constexpr size_t pair_ps_bytes = (((size_t) (kBatchRoom + 1) * sizeof(int32_t)) + 15u) & ~(size_t) 15u;
    const size_t iq1m_d_bytes = (t == T_IQ1_M) ? ((size_t) 2 * 128 * sizeof(float)) : 0u;
    return (size_t) 2 * 128 * 64 + (size_t) 4 * 64 * 64 + (size_t) grid_bytes(t) + iq1m_d_bytes + pair_ps_bytes;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t q4_ksign8(uint32_t v) {
    const uint32_t b = v & 0x7Fu;
    return b | ((__popc(b) & 1u) << 7);
}

__device__ __forceinline__ uint32_t q4_u8x4_f32_e4m3x4_sign(uint32_t u4, float sc, float neg_bias_sc, uint32_t sgn4) {
    // u4 holds 4 unsigned IQ grid bytes in [1..62]; sgn4 low 4 bits hold signs (1 = negative).
    // Because 8388608.0f = 2^23 is an exact power of two, neg_bias_sc = -8388608.0f * sc is exact in FP32, so
    // fmaf(2^23 + u, sc, -(2^23 * sc)) is 0-ULP bit-identical to (float)u * sc with zero I2F and zero FADD.
    const float f0 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7650u)), sc, neg_bias_sc);
    const float f1 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7651u)), sc, neg_bias_sc);
    const float f2 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7652u)), sc, neg_bias_sc);
    const float f3 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7653u)), sc, neg_bias_sc);
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(f3), "f"(f2));
    const uint32_t smask = ((sgn4 & 0xFu) * 0x10204080u) & 0x80808080u;
    return ((uint32_t) lo16 | ((uint32_t) hi16 << 16)) ^ smask;
}

__device__ __forceinline__ uint32_t q4_s8x4_scale_e4m3x4(uint32_t q4, float sc) {
    // q4 holds 4 signed int8 values in {-9,-7,-1,+1,+7,+9}; sc = (2*sc3+1)*0.125f in [0.125..1.875].
    // Result lies in +/-[0.125..16.875] (e4m3 normal range; fp16 super-scale d is NEVER folded here!).
    // 8388736 = 2^23 + 128; sc has <=4 mantissa bits -> -8388736.0f * sc is 0-ULP bit-exact in FP32 with 0 I2F.
    const uint32_t u4 = q4 ^ 0x80808080u;
    const float neg_bias = sc * -8388736.0f;
    const float f0 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7650u)), sc, neg_bias);
    const float f1 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7651u)), sc, neg_bias);
    const float f2 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7652u)), sc, neg_bias);
    const float f3 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7653u)), sc, neg_bias);
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo16) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi16) : "f"(f2), "f"(f3));
    return (uint32_t) lo16 | ((uint32_t) hi16 << 16);
}

template <int WT, int HALF, int NW>
__device__ __forceinline__ uint4 q4_iq_e4m3_half(const uint32_t (&w)[NW], const uint8_t* __restrict__ grid) {
    constexpr int L0 = 2 * HALF;
    constexpr int L1 = 2 * HALF + 1;
    if constexpr (WT == T_IQ1_M) {
        // IQ1_M: shifted ternary grid * (2*sc+1) * 0.125 in +/-[0.125..16.875] (e4m3 normal range).
        // Super-scale d (~1e-4) is multiplied on the FP32 MMA accumulator per stage (never folded into e4m3!).
        // Convert each 8-weight sub-group immediately so q0..q3 never overlap in registers (keeps sm_89 STACK:0).
        const float sc_u = (float) (2u * ((w[2] >> (16 + 3 * HALF)) & 7u) + 1u) * 0.125f;
        uint32_t r0, r1, r2, r3;
        {
            const uint32_t qh_a = (w[1] >> (4 * L0)) & 0x0Fu;
            const uint32_t ga = iq1s_grid_gpu[((w[0] >> (8 * L0)) & 0xFFu) | ((qh_a & 7u) << 8)];
            const uint32_t off_a = (qh_a & 8u) ? 0x09090909u : 0x07070707u;
            r0 = q4_s8x4_scale_e4m3x4(((((ga & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u, sc_u);
            r1 = q4_s8x4_scale_e4m3x4((((((ga >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u, sc_u);
        }
        {
            const uint32_t qh_b = (w[1] >> (4 * L1)) & 0x0Fu;
            const uint32_t gb = iq1s_grid_gpu[((w[0] >> (8 * L1)) & 0xFFu) | ((qh_b & 7u) << 8)];
            const uint32_t off_b = (qh_b & 8u) ? 0x09090909u : 0x07070707u;
            r2 = q4_s8x4_scale_e4m3x4(((((gb & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u, sc_u);
            r3 = q4_s8x4_scale_e4m3x4((((((gb >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u, sc_u);
        }
        return make_uint4(r0, r1, r2, r3);
    }
    uint32_t u0, u1, u2, u3;
    uint32_t s_a, s_b;
    float sc;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(grid);
        const uint32_t ww = w[HALF];
        u0 = g[ww & 255u];
        u1 = g[(ww >> 8) & 255u];
        u2 = g[(ww >> 16) & 255u];
        u3 = g[ww >> 24];
        s_a = q4_ksign8(w[2] >> (7 * L0));
        s_b = q4_ksign8(w[2] >> (7 * L1));
        sc = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 16.0f;
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(grid);
        const uint32_t ww = w[HALF];
        const uint32_t qh = (w[3] >> 16) & 255u;
        u0 = g[(ww & 255u) | ((qh << (8 - 2 * L0)) & 256u)];
        u1 = g[((ww >> 8) & 255u) | ((qh << (7 - 2 * L0)) & 256u)];
        u2 = g[((ww >> 16) & 255u) | ((qh << (8 - 2 * L1)) & 256u)];
        u3 = g[(ww >> 24) | ((qh << (7 - 2 * L1)) & 256u)];
        s_a = (w[2] >> (8 * L0)) & 255u;
        s_b = (w[2] >> (8 * L1)) & 255u;
        sc = (half_at(w[3]) * 64.0f) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        const uint2 ea = g[(w[0] >> (8 * L0)) & 255u];
        const uint2 eb = g[(w[0] >> (8 * L1)) & 255u];
        u0 = ea.x; u1 = ea.y; u2 = eb.x; u3 = eb.y;
        s_a = q4_ksign8(w[1] >> (7 * L0));
        s_b = q4_ksign8(w[1] >> (7 * L1));
        sc = half_at(w[2]) * (float) ((w[1] >> 27) | 1u) * 8.0f;
    } else if constexpr (WT == T_IQ2_XS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        const uint32_t ca = w[HALF] & 0xFFFFu;
        const uint32_t cb = w[HALF] >> 16;
        const uint2 ea = g[ca & 511u];
        const uint2 eb = g[cb & 511u];
        u0 = ea.x; u1 = ea.y; u2 = eb.x; u3 = eb.y;
        s_a = q4_ksign8(ca >> 9);
        s_b = q4_ksign8(cb >> 9);
        const uint32_t sc4 = (w[2] >> (16 + 4 * HALF)) & 15u;
        sc = half_at(w[2]) * (float) (2 * sc4 + 1) * 8.0f;
    } else {  // T_IQ2_S
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        const uint32_t qh = (w[2] >> 16) & 255u;
        const uint2 ea = g[((w[0] >> (8 * L0)) & 255u) | ((qh << (8 - 2 * L0)) & 0x300u)];
        const uint2 eb = g[((w[0] >> (8 * L1)) & 255u) | ((qh << (8 - 2 * L1)) & 0x300u)];
        u0 = ea.x; u1 = ea.y; u2 = eb.x; u3 = eb.y;
        s_a = (w[1] >> (8 * L0)) & 255u;
        s_b = (w[1] >> (8 * L1)) & 255u;
        const uint32_t sc4 = (w[2] >> (24 + 4 * HALF)) & 15u;
        sc = half_at(w[2]) * (float) (2 * sc4 + 1) * 8.0f;
    }
    const float neg_bias_sc = sc * -8388608.0f;
    return make_uint4(q4_u8x4_f32_e4m3x4_sign(u0, sc, neg_bias_sc, s_a),
                      q4_u8x4_f32_e4m3x4_sign(u1, sc, neg_bias_sc, s_a >> 4),
                      q4_u8x4_f32_e4m3x4_sign(u2, sc, neg_bias_sc, s_b),
                      q4_u8x4_f32_e4m3x4_sign(u3, sc, neg_bias_sc, s_b >> 4));
}


template <int WW, bool K_W_INV = false, bool DM16 = false>
__device__ __forceinline__ void down_epilogue_coalesced_rowscale_split64(
    uint8_t* __restrict__ smem_base, float* __restrict__ dm, const float (&acc)[4][4][4],
    int row0, int nrows, int rbase, const uint8_t* __restrict__ h_e8_base) {
    static_assert((kMoeEmbd & 7) == 0, "down_epilogue_coalesced_rowscale_split64 requires kMoeEmbd % 8 == 0");
    const int ep_tid = threadIdx.x;
    const int ep_lane = ep_tid & 31;
    const int ep_warp = ep_tid >> 5;
    const int ep_g = ep_lane >> 2;
    const int ep_tig = ep_lane & 3;
    const int ep_wf = ep_warp % WW;
    const int ep_nb0 = 16 * (ep_warp / WW);
    float* ep32 = reinterpret_cast<float*>(smem_base + ep_warp * kDownEpBytes);
    const int col_base = rbase + 64 * ep_wf;
    const int c_lane = ep_lane & 7;
    const int r_off = ep_lane >> 3;
    constexpr size_t H_STRIDE = (size_t) D_ROWS_K * 2u;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int rbase_n = 64 * (n >> 1) + ep_nb0 + 8 * (n & 1);
        if (rbase_n < nrows) {
            const int r_a = rbase_n + 2 * ep_tig;
            const int r_b = r_a + 1;
            float sc_a = (r_a < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_a) * H_STRIDE + D_ROWS_K) : 0.0f;
            float sc_b = (r_b < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_b) * H_STRIDE + D_ROWS_K) : 0.0f;
            if constexpr (K_W_INV) { sc_a *= 0.015625f; sc_b *= 0.015625f; }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float sc = (q & 1) ? sc_b : sc_a;
                        ep32[(2 * ep_tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + ep_g] = acc[2 * p + ii][n][q] * sc;
                    }
                }
                __syncwarp();
                const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int lr = r_off + 4 * rh;
                    const int r = rbase_n + lr;
                    if (r < nrows) {
                        const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                        if constexpr (DM16) {
                            auto clamp_f16 = [](float x) -> float {
                                return (x > 65504.0f) ? 65504.0f : ((x < -65504.0f) ? -65504.0f : x);
                            };
                            const __half2 lo = __floats2half2_rn(clamp_f16(v4.x), clamp_f16(v4.y));
                            const __half2 hi = __floats2half2_rn(clamp_f16(v4.z), clamp_f16(v4.w));
                            uint2 pk;
                            pk.x = *reinterpret_cast<const uint32_t*>(&lo);
                            pk.y = *reinterpret_cast<const uint32_t*>(&hi);
                            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col) = pk;
                        } else {
                            *reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col) = v4;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}
#include "strata/agx/cuda/moe_prefill_load_unit_agx.cuh"
#endif

__global__ void __launch_bounds__(256, 4)
q4_x16_to_e4m3_kernel(const uint16_t* __restrict__ x16, uint8_t* __restrict__ x_e8, int64_t n_vec16) {
    static_assert((GU_ROWS_K % 16) == 0, "q4_x16_to_e4m3_kernel requires GU_ROWS_K % 16 == 0");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(x16);
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(x_e8);
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n_vec16; i += (int64_t) gridDim.x * 256) {
        const uint2 e0 = q4_f16x8_e4m3x8(src4[2 * i]);
        const uint2 e1 = q4_f16x8_e4m3x8(src4[2 * i + 1]);
        dst4[i] = make_uint4(e0.x, e0.y, e1.x, e1.y);
    }
#else
    (void) x16; (void) x_e8; (void) n_vec16;
#endif
}

// In-place FP16 -> per-row-scaled E4M3 quantization of H ([rows][D_ROWS_K] at 2*D_ROWS_K-byte row stride).
// Each CTA (128 threads) owns one row exclusively: loads all D_ROWS_K FP16s into registers, computes exact row amax,
// writes D_ROWS_K E4M3 bytes at offset 0 and float row_scale = amax/448 at offset D_ROWS_K. Zero extra VRAM!
__global__ void __launch_bounds__(128, 4)
q4_h16_inplace_e4m3_kernel(uint8_t* __restrict__ h_buf, const int32_t* __restrict__ off, int e0, int e1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int64_t r_start = (int64_t) off[e0];
    const int64_t r_end = (int64_t) off[e1];
    constexpr int ELEMS = D_ROWS_K;
    constexpr int PER_T = ELEMS / 128; // 4 for D_ROWS_K=512
    static_assert(ELEMS % 128 == 0 && (PER_T == 4 || PER_T == 8), "q4_h16_inplace_e4m3_kernel expects D_ROWS_K=512 or 1024");
    const int tid = threadIdx.x;
    __shared__ float smax[4];
    for (int64_t row = r_start + (int64_t) blockIdx.x; row < r_end; row += (int64_t) gridDim.x) {
        uint8_t* row_p = h_buf + row * (size_t) (ELEMS * 2);
        float vals[PER_T];
        float am = 0.0f;
        if constexpr (PER_T == 4) {
            const uint2 v = *reinterpret_cast<const uint2*>(row_p + tid * 8);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
            am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        } else {
            const uint4 v = *reinterpret_cast<const uint4*>(row_p + tid * 16);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
            vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
            am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
        for (int off_s = 16; off_s > 0; off_s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off_s));
        if ((tid & 31) == 0) smax[tid >> 5] = am;
        __syncthreads();
        if (tid < 4) {
            float bm = smax[tid];
            bm = fmaxf(bm, __shfl_xor_sync(0x0fu, bm, 1));
            bm = fmaxf(bm, __shfl_xor_sync(0x0fu, bm, 2));
            if (tid == 0) smax[0] = bm;
        }
        __syncthreads();
        const float row_am = smax[0];
        const float scale = row_am * (1.0f / 448.0f);
        const float inv = (row_am > 0.0f) ? (448.0f / row_am) : 0.0f;
        if constexpr (PER_T == 4) {
            uint16_t c0, c1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c0) : "f"(vals[1] * inv), "f"(vals[0] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c1) : "f"(vals[3] * inv), "f"(vals[2] * inv));
            *reinterpret_cast<uint32_t*>(row_p + tid * 4) = (uint32_t) c0 | ((uint32_t) c1 << 16);
        } else {
            uint16_t c0, c1, c2, c3;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c0) : "f"(vals[1] * inv), "f"(vals[0] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c1) : "f"(vals[3] * inv), "f"(vals[2] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c2) : "f"(vals[5] * inv), "f"(vals[4] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c3) : "f"(vals[7] * inv), "f"(vals[6] * inv));
            *reinterpret_cast<uint2*>(row_p + tid * 8) = make_uint2((uint32_t) c0 | ((uint32_t) c1 << 16),
                                                                    (uint32_t) c2 | ((uint32_t) c3 << 16));
        }
        if (tid == 0) *reinterpret_cast<float*>(row_p + ELEMS) = scale;
        __syncthreads();
    }
#else
    (void) h_buf; (void) off; (void) e0; (void) e1;
#endif
}

template <int WT, bool GU, bool DM16 = false>
__device__ __forceinline__ void
native_f16a_i8tc_async_body(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                            const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int NT = 256, WW = 2, WR = 128, TR = 128, WLD_E8 = 64, AB_E8 = 64;
    constexpr int WT_BYTES = WR * WLD_E8;     // 8192 B (2x = 16 KB)
    constexpr int ACT_HALF = 64 * AB_E8;      // 4096 B (one 64-row tile half)
    constexpr int ACT_STAGE = 2 * ACT_HALF;   // 8192 B (128-row paired tile, 2x = 16 KB)
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr bool IS_KSCALAR = q4_kscalar_fp8_type(WT);
    constexpr bool USE_W_PRESCALE = q4_fp8_w_prescale(WT);
    constexpr bool IS_BLK64 = (WT == T_Q2_0);
    constexpr int BS = q4_f16a_block_bytes(WT);
    constexpr int RAW = IS_KSCALAR ? 1 : (WT == T_IQ1_M ? raw_words(WT) : (raw_words(WT) > 5 ? raw_words(WT) : 5));
    constexpr int NP_K = (IS_KSCALAR || WT == T_IQ1_M) ? 1 : NP;
    static_assert(kBatchRoom <= 512, "pair_ps scan assumes kBatchRoom <= 512");
    static_assert((size_t) (NT / 32) * kDownEpBytes <= (size_t) 2 * WT_BYTES + (size_t) 2 * ACT_STAGE,
                  "down epilogue scratch exceeds wt+stages SMEM");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                       // [2][128][64] XOR-swizzled E4M3 weights (16 KB)
    uint8_t* stages = wt + 2 * WT_BYTES;                      // [2][2][64][64] XOR-swizzled E4M3 acts (16 KB)
    uint8_t* sgrid_sm = stages + 2 * ACT_STAGE;               // IQ codebook IN SMEM (1..8 KB)
    constexpr size_t IQ1M_D_BYTES = (WT == T_IQ1_M) ? ((size_t) 2 * WR * sizeof(float)) : 0u;
    [[maybe_unused]] float* iq1m_d = reinterpret_cast<float*>(sgrid_sm + grid_bytes(WT)); // [2][128] FP32 d for T_IQ1_M
    int32_t* pair_ps = reinterpret_cast<int32_t*>(sgrid_sm + grid_bytes(WT) + IQ1M_D_BYTES); // [kBatchRoom + 1] paired-tile prefix sum

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb0 = 16 * (warp / WW);
    const uint8_t* sgrid = nullptr;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid_sm)[i] = gs[i];
        sgrid = sgrid_sm;
    }

    // Build exact contiguous prefix sum of 128-row paired tiles per expert in [b.e0, b.e1) using wt as scratch.
    const int n_exp = b.e1 - b.e0;
    int32_t* scan_tmp = reinterpret_cast<int32_t*>(wt);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = c * NT + tid;
        int32_t v = (idx < n_exp) ? ((tb.off[b.e0 + idx + 1] - tb.off[b.e0 + idx] + (TR - 1)) >> 7) : 0;
        int32_t inc = v;
#pragma unroll
        for (int off_s = 1; off_s < 32; off_s <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, inc, off_s);
            if (lane >= off_s) inc += up;
        }
        if (lane == 31) scan_tmp[c * 8 + warp] = inc;
        if (idx < n_exp) scan_tmp[16 + idx] = inc - v;
    }
    __syncthreads();
    if (tid < 16) {
        const int32_t wv = scan_tmp[tid];
        int32_t winc = wv;
#pragma unroll
        for (int off_s = 1; off_s < 16; off_s <<= 1) {
            const int32_t up = __shfl_up_sync(0x0000ffffu, winc, off_s);
            if (tid >= off_s) winc += up;
        }
        scan_tmp[tid] = winc - wv;
        if (tid == 15) pair_ps[n_exp] = winc;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = c * NT + tid;
        if (idx < n_exp) pair_ps[idx] = scan_tmp[c * 8 + warp] + scan_tmp[16 + idx];
    }
    __syncthreads();

    const int lm = lane >> 3, l8 = lane & 7;
    const int swiz_l8 = l8 >> 1;
    const int a_off0 = (64 * (warp % WW) + 8 * (lm & 1) + l8) * WLD_E8 + 16 * ((lm >> 1) ^ swiz_l8);
    const int b_off0 = (nb0 + 8 * (lm >> 1) + l8) * AB_E8 + 16 * ((lm & 1) ^ swiz_l8);
    const int ur = tid >> 1, uj = tid & 1;
    const int wt_off0 = ur * WLD_E8 + 16 * ((2 * uj) ^ ((ur >> 1) & 3));
    const int dr = tid >> 2, dq = tid & 3;
    const int act_dst_off = dr * AB_E8 + 16 * (dq ^ ((dr >> 1) & 3));

    const int total_pairs = pair_ps[n_exp];
    const int nwork = total_pairs * NFB;
    bool need_entry_sync = false;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int pair_idx = w / NFB;
        const int fb = w % NFB;
        int lo = 0, hi = n_exp;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (pair_ps[mid] <= pair_idx) lo = mid;
            else hi = mid;
        }
        const int e = b.e0 + lo;
        const int row0 = tb.off[e] + (pair_idx - pair_ps[lo]) * TR;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const bool has_hi = nrows > 64;
        const uint8_t* blob = b.blob[lo];
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (fb * WR + ur) * geo.d_row;
        const uint8_t* row_end = wrow + (GU ? geo.gu_row : geo.d_row);

        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (IS_BLK64) return wrow + (size_t) s * BS;
            else return wrow + (size_t) (s >> 2) * BS;
        };
        auto sub = [&](int s) -> int {
            if constexpr (IS_BLK64) return uj;
            else return 2 * (s & 3) + uj;
        };
        auto prefetch_sb = [&](int sb) {
            if constexpr (IS_BLK64) {
                if (sb * 4 >= NS) return;
                const uint8_t* p = wrow + (size_t) (sb * 4) * BS;
                pf_l2(p);
                pf_l2(p + 64);
            } else {
                if (sb >= NS / 4) return;
                const uint8_t* p = wrow + (size_t) sb * BS;
                pf_l2(p);
                if (BS > 64) pf_l2(p + 64);
                if (BS > 128) pf_l2(p + 128);
            }
        };
        constexpr int PF = 2;
        if constexpr (GU) {
            if (uj == 0) { prefetch_sb(0); prefetch_sb(1); }
        } else if (uj == 0) {
            for (int o = 0; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, (int) geo.d_row - 1));
        }

        const uint8_t* dp_e8_lo = nullptr;
        const uint8_t* dp_e8_hi = nullptr;
        if (dr < nrows) {
            if constexpr (GU) {
                const int sr0 = src[row0 + dr];
                if (sr0 >= 0) dp_e8_lo = act_u8 + (size_t) sr0 * (size_t) GU_ROWS_K + dq * 16;
            } else {
                dp_e8_lo = act_u8 + (size_t) (row0 + dr) * ((size_t) D_ROWS_K * 2u) + dq * 16;
            }
        }
        if (has_hi && (64 + dr) < nrows) {
            if constexpr (GU) {
                const int sr1 = src[row0 + 64 + dr];
                if (sr1 >= 0) dp_e8_hi = act_u8 + (size_t) sr1 * (size_t) GU_ROWS_K + dq * 16;
            } else {
                dp_e8_hi = act_u8 + (size_t) (row0 + 64 + dr) * ((size_t) D_ROWS_K * 2u) + dq * 16;
            }
        }

        if constexpr (GU) {
            if (need_entry_sync) __syncthreads();
            need_entry_sync = true;
        }

        auto load_act = [&](int s) {
            uint8_t* dst0 = stages + (s & 1) * ACT_STAGE + act_dst_off;
            if (dp_e8_lo != nullptr) cp16(dst0, dp_e8_lo + s * 64);
            else *reinterpret_cast<uint4*>(dst0) = make_uint4(0u, 0u, 0u, 0u);
            if (has_hi) {
                uint8_t* dst1 = dst0 + ACT_HALF;
                if (dp_e8_hi != nullptr) cp16(dst1, dp_e8_hi + s * 64);
                else *reinterpret_cast<uint4*>(dst1) = make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto put_h0 = [&](const uint32_t (&raw)[RAW], int buf) {
            if constexpr (!IS_KSCALAR) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + wt_off0) = q4_iq_e4m3_half<WT, 0>(raw, sgrid);
                if constexpr (WT == T_IQ1_M) {
                    if (uj == 0) iq1m_d[buf * WR + ur] = half_at(raw[2] & 0xFFFFu);
                }
            }
        };
        auto put_h1 = [&](const uint32_t (&raw)[RAW], int buf) {
            if constexpr (!IS_KSCALAR) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + (wt_off0 ^ 16)) = q4_iq_e4m3_half<WT, 1>(raw, sgrid);
            }
        };
        auto put_ks_h0 = [&](int s_stage, int buf) {
            if constexpr (IS_KSCALAR) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + wt_off0) = q4_kscalar_e4m3_half<WT, 0>(unit(s_stage), row_end, sub(s_stage));
            }
        };
        auto put_ks_h1 = [&](int s_stage, int buf) {
            if constexpr (IS_KSCALAR) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + (wt_off0 ^ 16)) = q4_kscalar_e4m3_half<WT, 1>(unit(s_stage), row_end, sub(s_stage));
            }
        };

        load_act(0);
        cp_commit();

        uint32_t raw[RAW] = {};
        uint32_t pc[NP_K];
        auto issue = [&](int s) {
            if constexpr (!IS_KSCALAR && WT != T_IQ1_M) { LdIssue l{pc, 0}; uint32_t tmp[5]; load_unit_l<WT>(l, unit(s), sub(s), tmp); }
        };
        auto take = [&](int s) {
            if constexpr (!IS_KSCALAR && WT != T_IQ1_M) { LdTake l{pc, 0}; load_unit_l<WT>(l, unit(s), sub(s), raw); }
            else if constexpr (WT == T_IQ1_M) { load_unit<WT>(unit(s), sub(s), raw); }
        };
        if constexpr (IS_KSCALAR) {
            put_ks_h0(0, 0);
            put_ks_h1(0, 0);
        } else {
            load_unit<WT>(unit(0), sub(0), raw);
            if (2 < NS) issue(2);
            put_h0(raw, 0);
            put_h1(raw, 0);
            if (1 < NS) load_unit<WT>(unit(1), sub(1), raw);
        }

        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;
        const bool on2 = (64 + nb0) < nrows;
        const bool on3 = (64 + nb0 + 8) < nrows;
        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        for (int s = 0; s < NS; ++s) {
            cp_wait<0>();
            __syncthreads();
            if (s + 1 < NS) {
                load_act(s + 1);
                cp_commit();
            }
            if constexpr (GU) {
                if ((s & 3) == 0 && uj == 0) prefetch_sb((s >> 2) + PF);
            }
            const uint8_t* Wbuf = wt + (s & 1) * WT_BYTES;
            const uint8_t* Abuf0 = stages + (s & 1) * ACT_STAGE;
            const uint8_t* Abuf1 = Abuf0 + ACT_HALF;
            auto mma_half = [&](int h) {
                if (!on0) return;
                const uint8_t* W = Wbuf + (h == 0 ? a_off0 : (a_off0 ^ 32));
                if constexpr (WT == T_IQ1_M) {
                    const float* Wd = iq1m_d + (s & 1) * WR + (64 * (warp % WW) + (lane >> 2));
                    uint32_t bq[4];
                    ldsm4(bq, Abuf0 + (h == 0 ? b_off0 : (b_off0 ^ 32)));
                    uint32_t a[4];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        ldsm4(a, W + 16 * i * WLD_E8);
                        float tacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma32_e4m3(tacc, a, bq[0], bq[1]);
                        const float da = Wd[16 * i];
                        const float db = Wd[16 * i + 8];
                        if (i == 0) {
                            acc[0][0][0] = fmaf(da, tacc[0], acc[0][0][0]);
                            acc[0][0][1] = fmaf(da, tacc[1], acc[0][0][1]);
                            acc[0][0][2] = fmaf(db, tacc[2], acc[0][0][2]);
                            acc[0][0][3] = fmaf(db, tacc[3], acc[0][0][3]);
                        } else if (i == 1) {
                            acc[1][0][0] = fmaf(da, tacc[0], acc[1][0][0]);
                            acc[1][0][1] = fmaf(da, tacc[1], acc[1][0][1]);
                            acc[1][0][2] = fmaf(db, tacc[2], acc[1][0][2]);
                            acc[1][0][3] = fmaf(db, tacc[3], acc[1][0][3]);
                        } else if (i == 2) {
                            acc[2][0][0] = fmaf(da, tacc[0], acc[2][0][0]);
                            acc[2][0][1] = fmaf(da, tacc[1], acc[2][0][1]);
                            acc[2][0][2] = fmaf(db, tacc[2], acc[2][0][2]);
                            acc[2][0][3] = fmaf(db, tacc[3], acc[2][0][3]);
                        } else {
                            acc[3][0][0] = fmaf(da, tacc[0], acc[3][0][0]);
                            acc[3][0][1] = fmaf(da, tacc[1], acc[3][0][1]);
                            acc[3][0][2] = fmaf(db, tacc[2], acc[3][0][2]);
                            acc[3][0][3] = fmaf(db, tacc[3], acc[3][0][3]);
                        }
                        if (on1) {
                            tacc[0] = tacc[1] = tacc[2] = tacc[3] = 0.0f;
                            mma32_e4m3(tacc, a, bq[2], bq[3]);
                            if (i == 0) {
                                acc[0][1][0] = fmaf(da, tacc[0], acc[0][1][0]);
                                acc[0][1][1] = fmaf(da, tacc[1], acc[0][1][1]);
                                acc[0][1][2] = fmaf(db, tacc[2], acc[0][1][2]);
                                acc[0][1][3] = fmaf(db, tacc[3], acc[0][1][3]);
                            } else if (i == 1) {
                                acc[1][1][0] = fmaf(da, tacc[0], acc[1][1][0]);
                                acc[1][1][1] = fmaf(da, tacc[1], acc[1][1][1]);
                                acc[1][1][2] = fmaf(db, tacc[2], acc[1][1][2]);
                                acc[1][1][3] = fmaf(db, tacc[3], acc[1][1][3]);
                            } else if (i == 2) {
                                acc[2][1][0] = fmaf(da, tacc[0], acc[2][1][0]);
                                acc[2][1][1] = fmaf(da, tacc[1], acc[2][1][1]);
                                acc[2][1][2] = fmaf(db, tacc[2], acc[2][1][2]);
                                acc[2][1][3] = fmaf(db, tacc[3], acc[2][1][3]);
                            } else {
                                acc[3][1][0] = fmaf(da, tacc[0], acc[3][1][0]);
                                acc[3][1][1] = fmaf(da, tacc[1], acc[3][1][1]);
                                acc[3][1][2] = fmaf(db, tacc[2], acc[3][1][2]);
                                acc[3][1][3] = fmaf(db, tacc[3], acc[3][1][3]);
                            }
                        }
                    }
                    if (on2) {
                        ldsm4(bq, Abuf1 + (h == 0 ? b_off0 : (b_off0 ^ 32)));
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            ldsm4(a, W + 16 * i * WLD_E8);
                            float tacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma32_e4m3(tacc, a, bq[0], bq[1]);
                            const float da = Wd[16 * i];
                            const float db = Wd[16 * i + 8];
                            if (i == 0) {
                                acc[0][2][0] = fmaf(da, tacc[0], acc[0][2][0]);
                                acc[0][2][1] = fmaf(da, tacc[1], acc[0][2][1]);
                                acc[0][2][2] = fmaf(db, tacc[2], acc[0][2][2]);
                                acc[0][2][3] = fmaf(db, tacc[3], acc[0][2][3]);
                            } else if (i == 1) {
                                acc[1][2][0] = fmaf(da, tacc[0], acc[1][2][0]);
                                acc[1][2][1] = fmaf(da, tacc[1], acc[1][2][1]);
                                acc[1][2][2] = fmaf(db, tacc[2], acc[1][2][2]);
                                acc[1][2][3] = fmaf(db, tacc[3], acc[1][2][3]);
                            } else if (i == 2) {
                                acc[2][2][0] = fmaf(da, tacc[0], acc[2][2][0]);
                                acc[2][2][1] = fmaf(da, tacc[1], acc[2][2][1]);
                                acc[2][2][2] = fmaf(db, tacc[2], acc[2][2][2]);
                                acc[2][2][3] = fmaf(db, tacc[3], acc[2][2][3]);
                            } else {
                                acc[3][2][0] = fmaf(da, tacc[0], acc[3][2][0]);
                                acc[3][2][1] = fmaf(da, tacc[1], acc[3][2][1]);
                                acc[3][2][2] = fmaf(db, tacc[2], acc[3][2][2]);
                                acc[3][2][3] = fmaf(db, tacc[3], acc[3][2][3]);
                            }
                            if (on3) {
                                tacc[0] = tacc[1] = tacc[2] = tacc[3] = 0.0f;
                                mma32_e4m3(tacc, a, bq[2], bq[3]);
                                if (i == 0) {
                                    acc[0][3][0] = fmaf(da, tacc[0], acc[0][3][0]);
                                    acc[0][3][1] = fmaf(da, tacc[1], acc[0][3][1]);
                                    acc[0][3][2] = fmaf(db, tacc[2], acc[0][3][2]);
                                    acc[0][3][3] = fmaf(db, tacc[3], acc[0][3][3]);
                                } else if (i == 1) {
                                    acc[1][3][0] = fmaf(da, tacc[0], acc[1][3][0]);
                                    acc[1][3][1] = fmaf(da, tacc[1], acc[1][3][1]);
                                    acc[1][3][2] = fmaf(db, tacc[2], acc[1][3][2]);
                                    acc[1][3][3] = fmaf(db, tacc[3], acc[1][3][3]);
                                } else if (i == 2) {
                                    acc[2][3][0] = fmaf(da, tacc[0], acc[2][3][0]);
                                    acc[2][3][1] = fmaf(da, tacc[1], acc[2][3][1]);
                                    acc[2][3][2] = fmaf(db, tacc[2], acc[2][3][2]);
                                    acc[2][3][3] = fmaf(db, tacc[3], acc[2][3][3]);
                                } else {
                                    acc[3][3][0] = fmaf(da, tacc[0], acc[3][3][0]);
                                    acc[3][3][1] = fmaf(da, tacc[1], acc[3][3][1]);
                                    acc[3][3][2] = fmaf(db, tacc[2], acc[3][3][2]);
                                    acc[3][3][3] = fmaf(db, tacc[3], acc[3][3][3]);
                                }
                            }
                        }
                    }
                } else {
                    const uint8_t* sa0 = Abuf0 + (h == 0 ? b_off0 : (b_off0 ^ 32));
                    uint32_t bq0[4];
                    ldsm4(bq0, sa0);
                    if (on2) {
                        const uint8_t* sa1 = Abuf1 + (h == 0 ? b_off0 : (b_off0 ^ 32));
                        uint32_t bq1[4];
                        ldsm4(bq1, sa1);
                        uint32_t a[4];
                        if (on3) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                ldsm4(a, W + 16 * i * WLD_E8);
                                mma32_e4m3(acc[i][0], a, bq0[0], bq0[1]);
                                mma32_e4m3(acc[i][1], a, bq0[2], bq0[3]);
                                mma32_e4m3(acc[i][2], a, bq1[0], bq1[1]);
                                mma32_e4m3(acc[i][3], a, bq1[2], bq1[3]);
                            }
                        } else {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                ldsm4(a, W + 16 * i * WLD_E8);
                                mma32_e4m3(acc[i][0], a, bq0[0], bq0[1]);
                                mma32_e4m3(acc[i][1], a, bq0[2], bq0[3]);
                                mma32_e4m3(acc[i][2], a, bq1[0], bq1[1]);
                            }
                        }
                    } else if (on1) {
                        uint32_t a[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            ldsm4(a, W + 16 * i * WLD_E8);
                            mma32_e4m3(acc[i][0], a, bq0[0], bq0[1]);
                            mma32_e4m3(acc[i][1], a, bq0[2], bq0[3]);
                        }
                    } else {
                        uint32_t a[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            ldsm4(a, W + 16 * i * WLD_E8);
                            mma32_e4m3(acc[i][0], a, bq0[0], bq0[1]);
                        }
                    }
                }
            };
            // Interleave h=0 MMA with next-stage half-0 weight dequant, then h=1 MMA with half-1 + take/issue
            mma_half(0);
            if (s + 1 < NS) {
                if constexpr (IS_KSCALAR) put_ks_h0(s + 1, (s + 1) & 1);
                else put_h0(raw, (s + 1) & 1);
            }
            mma_half(1);
            if (s + 1 < NS) {
                if constexpr (IS_KSCALAR) {
                    put_ks_h1(s + 1, (s + 1) & 1);
                } else {
                    put_h1(raw, (s + 1) & 1);
                    if (s + 2 < NS) {
                        take(s + 2);
                        if (s + 3 < NS) issue(s + 3);
                    }
                }
            }
        }
        if constexpr (!GU) __syncthreads();
        if (on0) {
            if constexpr (GU) {
                const int ep_lane = threadIdx.x & 31;
                const int ep_g = ep_lane >> 2, ep_tig = ep_lane & 3;
                const int ep_wf = (threadIdx.x >> 5) % WW;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int rbase_n = 64 * (n >> 1) + nb0 + 8 * (n & 1);
                    if (rbase_n >= nrows) continue;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = rbase_n + 2 * ep_tig + c;
                        if (r < nrows) {
                            uint16_t* oh = out + (size_t) (row0 + r) * D_ROWS_K + (WR / 2) * fb + 32 * ep_wf + ep_g;
#pragma unroll
                            constexpr float kGuScale = USE_W_PRESCALE ? 0.03125f : 2.0f;
                            for (int i = 0; i < 4; ++i) {
                                const float gt = acc[i][n][c] * kGuScale, up = acc[i][n][2 + c] * kGuScale;
                                const float hv = (gt / (1.0f + expf(-gt))) * up;
                                oh[8 * i] = __half_as_ushort(__float2half(isfinite(hv) ? fminf(fmaxf(hv, -65504.0f), 65504.0f) : 0.0f));
                            }
                        }
                    }
                }
            } else {
                down_epilogue_coalesced_rowscale_split64<2, USE_W_PRESCALE, DM16>(smem, dm, acc, row0, nrows, fb * WR, act_u8);
            }
        }
        if constexpr (!GU) __syncthreads();
    }
#else
    (void) b; (void) geo; (void) tb; (void) act_u8; (void) src; (void) out; (void) dm;
#endif
}

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_f16a_i8tc_async_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                              const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
    native_f16a_i8tc_async_body<WT, GU, false>(b, geo, tb, act_u8, src, out, dm);
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
template <int WT>
__global__ void __launch_bounds__(256, 2)
native_f16a_i8tc_async_dm16_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                                   const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
    native_f16a_i8tc_async_body<WT, false, true>(b, geo, tb, act_u8, src, out, dm);
}
#endif


template <int WT, bool GU, bool DM16 = false>
static bool setup_async_e4m3_kernel(int dev, int& out_occ) noexcept {
    static std::atomic<int> s_occ[64]{};
    if (dev < 0 || dev >= 64) return false;
    int cached = s_occ[dev].load(std::memory_order_acquire);
    if (cached != 0) {
        if (cached < 0) return false;
        out_occ = cached;
        return true;
    }
    const size_t sm = q4_f16a_i8tc_async_smem_bytes(WT);
    cudaFuncAttributes fa{};
    cudaError_t e;
    int o = 0;
    if constexpr (DM16) {
        e = cudaFuncGetAttributes(&fa, native_f16a_i8tc_async_dm16_kernel<WT>);
        if (e != cudaSuccess || fa.binaryVersion < 89) { (void) cudaGetLastError(); s_occ[dev].store(-1); return false; }
        (void) cudaFuncSetAttribute(native_f16a_i8tc_async_dm16_kernel<WT>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (sm > 49152u)
            (void) cudaFuncSetAttribute(native_f16a_i8tc_async_dm16_kernel<WT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_i8tc_async_dm16_kernel<WT>, 256, sm);
    } else {
        e = cudaFuncGetAttributes(&fa, native_f16a_i8tc_async_kernel<WT, GU>);
        if (e != cudaSuccess || fa.binaryVersion < 89) { (void) cudaGetLastError(); s_occ[dev].store(-1); return false; }
        (void) cudaFuncSetAttribute(native_f16a_i8tc_async_kernel<WT, GU>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (sm > 49152u)
            (void) cudaFuncSetAttribute(native_f16a_i8tc_async_kernel<WT, GU>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_i8tc_async_kernel<WT, GU>, 256, sm);
    }
    if (e != cudaSuccess || o < 1) {
        std::fprintf(stderr, "strata-agx: setup_async_e4m3 fail WT=%d GU=%d DM16=%d dev=%d sm=%zu o=%d bv=%d err=%s\n",
                     WT, (int) GU, (int) DM16, dev, sm, o, fa.binaryVersion, cudaGetErrorString(e));
        std::fflush(stderr);
        (void) cudaGetLastError();
        s_occ[dev].store(-1);
        return false;
    }
    s_occ[dev].store(o, std::memory_order_release);
    out_occ = o;
    return true;
}

static inline bool e4m3_type_supported(int t) noexcept {
    return t == T_Q2_K || t == T_Q3_K || t == T_Q2_0 || t == T_Q4_K || t == T_Q5_K ||
           t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ1_M;
}

static inline bool is_agx_only_pair(int gu_type, int d_type) noexcept {
    return gu_type == T_IQ1_M || gu_type == T_Q2_K || gu_type == T_Q3_K || gu_type == T_Q2_0 ||
           gu_type == T_Q4_K || gu_type == T_Q5_K ||
           d_type == T_IQ1_M || d_type == T_Q2_K || d_type == T_Q3_K || d_type == T_Q2_0 ||
           d_type == T_Q4_K || d_type == T_Q5_K;
}

#ifdef _STRATA_AGX_UNDEF_Q4_OPT
#undef STRATA_Q4_OPT
#undef _STRATA_AGX_UNDEF_Q4_OPT
#endif

}  // namespace

// ---- Shared Lane A MoE FP16 context accessors ----
void set_moe_f16a_context(const void* x16, size_t h_bytes, int64_t n_tok, void* stream) noexcept {
    tl_x16 = x16;
    tl_h_bytes = h_bytes;
    tl_n_tok = n_tok;
    tl_stream = stream;
}
void clear_moe_f16a_context() noexcept {
    tl_x16 = nullptr;
    tl_h_bytes = 0;
    tl_n_tok = 0;
    tl_stream = nullptr;
}
void agx_get_moe_f16a_context(const void*& x16, size_t& h_bytes, int64_t& n_tok, void*& stream) noexcept {
    x16 = tl_x16;
    h_bytes = tl_h_bytes;
    n_tok = tl_n_tok;
    stream = tl_stream;
}

bool moe_e4m3_async_supported(int gu_type, int d_type) noexcept {
    if constexpr (!kKqDownGeo) return false;
    const auto& fl = flags();
    if (!fl.moe_async_pipe && !fl.moe_kscalar_fp8 && !fl.moe_iq1m_fused) return false;
    int dev = -1;
    const int cc = agx_query_cc(dev);
    if (!e4m3_moe_allowed_on_cc(cc)) return false;
    return e4m3_type_supported(gu_type) && e4m3_type_supported(d_type);
}

bool moe_e4m3_async_wide_ready() noexcept {
    if constexpr (!kKqDownGeo) return false;
    const auto& fl = flags();
    if (!fl.moe_async_pipe && !fl.moe_kscalar_fp8 && !fl.moe_iq1m_fused) return false;
    int dev = -1;
    return e4m3_moe_allowed_on_cc(agx_query_cc(dev));
}

bool try_moe_e4m3_async_dm16_wide(const WideBatch& b, const NativeGeom& g,
                                  int n_expert, int64_t n, const void* scratch, const void* xa,
                                  const int32_t* src, void* ha, float* dm, void* stream,
                                  bool want_dm16, bool* dm16_used_out) {
    if (dm16_used_out) *dm16_used_out = false;
    if constexpr (!kKqDownGeo) return false;
    const auto& fl = flags();
    if (!fl.moe_async_pipe && !fl.moe_kscalar_fp8 && !fl.moe_iq1m_fused) return false;
    if (!e4m3_type_supported(g.gu_type) || !e4m3_type_supported(g.d_type)) return false;
    const int64_t k_used = strata::core::kCompiledGeometry.n_expert_used;
    const int64_t n_tok = (tl_n_tok > 0) ? tl_n_tok : (n / std::max<int64_t>(1, k_used));
    const size_t need_h = (size_t) n * (size_t) D_ROWS_K * 2u;
    const bool agx_only = is_agx_only_pair(g.gu_type, g.d_type);
    const auto decline = [&](const char* why) -> bool {
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr,
                         "strata-agx: dm16 decline (%s) agx_only=%d gu=%d d=%d n=%lld n_tok=%lld tl_x16=%p xa=%p ha=%p dm=%p h_bytes=%zu need_h=%zu\n",
                         why, (int) agx_only, g.gu_type, g.d_type, (long long) n, (long long) n_tok,
                         tl_x16, xa, ha, (const void*) dm, tl_h_bytes, need_h);
            std::fflush(stderr);
        }
        return false;
    };
    const int64_t min_tok = (agx_only && tl_x16 != nullptr) ? 1 : std::max<int64_t>(256, fl.moe_kscalar_min_t);
    if (n_tok < min_tok) return decline("n_tok");
    if (!tl_x16 || !xa || xa == tl_x16 || !ha || !dm) return decline("null_or_alias");
    if (((reinterpret_cast<uintptr_t>(tl_x16) | reinterpret_cast<uintptr_t>(xa) |
          reinterpret_cast<uintptr_t>(ha)) & 15u) != 0u) return decline("align16");
    if (tl_h_bytes < need_h) return decline("h_bytes");

    int dev = -1, sms = 0;
    if (!e4m3_moe_allowed_on_cc(agx_query_cc(dev))) return decline("cc");
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void) cudaGetLastError();
        return decline("sms");
    }

    auto sf = static_cast<cudaStream_t>(stream);
    const Tables tb = make_tables_agx(scratch, n_expert);
    const bool use_dm16 = want_dm16 && fl.pf_dm16 && ((reinterpret_cast<uintptr_t>(dm) & 15u) == 0u);
    int occ_gu_chk = 1;
    bool gu_setup_ok = false;
    switch (g.gu_type) {
        case T_Q2_K:    gu_setup_ok = setup_async_e4m3_kernel<T_Q2_K, true, false>(dev, occ_gu_chk); break;
        case T_Q3_K:    gu_setup_ok = setup_async_e4m3_kernel<T_Q3_K, true, false>(dev, occ_gu_chk); break;
        case T_Q2_0:    gu_setup_ok = setup_async_e4m3_kernel<T_Q2_0, true, false>(dev, occ_gu_chk); break;
        case T_Q4_K:    gu_setup_ok = setup_async_e4m3_kernel<T_Q4_K, true, false>(dev, occ_gu_chk); break;
        case T_Q5_K:    gu_setup_ok = setup_async_e4m3_kernel<T_Q5_K, true, false>(dev, occ_gu_chk); break;
        case T_IQ2_XXS: gu_setup_ok = setup_async_e4m3_kernel<T_IQ2_XXS, true, false>(dev, occ_gu_chk); break;
        case T_IQ2_XS:  gu_setup_ok = setup_async_e4m3_kernel<T_IQ2_XS, true, false>(dev, occ_gu_chk); break;
        case T_IQ2_S:   gu_setup_ok = setup_async_e4m3_kernel<T_IQ2_S, true, false>(dev, occ_gu_chk); break;
        case T_IQ3_XXS: gu_setup_ok = setup_async_e4m3_kernel<T_IQ3_XXS, true, false>(dev, occ_gu_chk); break;
        case T_IQ3_S:   gu_setup_ok = setup_async_e4m3_kernel<T_IQ3_S, true, false>(dev, occ_gu_chk); break;
        case T_IQ1_M:   gu_setup_ok = setup_async_e4m3_kernel<T_IQ1_M, true, false>(dev, occ_gu_chk); break;
        default: break;
    }
    if (!gu_setup_ok) return decline("setup_gu");
    int occ_d_chk = 1;
    bool d_setup_ok = false;
    switch (g.d_type) {
        case T_Q2_K:    d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_Q2_K, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_Q2_K, false, false>(dev, occ_d_chk); break;
        case T_Q3_K:    d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_Q3_K, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_Q3_K, false, false>(dev, occ_d_chk); break;
        case T_Q2_0:    d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_Q2_0, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_Q2_0, false, false>(dev, occ_d_chk); break;
        case T_Q4_K:    d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_Q4_K, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_Q4_K, false, false>(dev, occ_d_chk); break;
        case T_Q5_K:    d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_Q5_K, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_Q5_K, false, false>(dev, occ_d_chk); break;
        case T_IQ2_XXS: d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_IQ2_XXS, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_IQ2_XXS, false, false>(dev, occ_d_chk); break;
        case T_IQ2_XS:  d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_IQ2_XS, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_IQ2_XS, false, false>(dev, occ_d_chk); break;
        case T_IQ2_S:   d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_IQ2_S, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_IQ2_S, false, false>(dev, occ_d_chk); break;
        case T_IQ3_XXS: d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_IQ3_XXS, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_IQ3_XXS, false, false>(dev, occ_d_chk); break;
        case T_IQ3_S:   d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_IQ3_S, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_IQ3_S, false, false>(dev, occ_d_chk); break;
        case T_IQ1_M:   d_setup_ok = (use_dm16 && setup_async_e4m3_kernel<T_IQ1_M, false, true>(dev, occ_d_chk)) || setup_async_e4m3_kernel<T_IQ1_M, false, false>(dev, occ_d_chk); break;
        default: break;
    }
    if (!d_setup_ok) return decline("setup_d");
    const int64_t n_vec16 = (n_tok * (int64_t) GU_ROWS_K) / 16;
    if (n_vec16 > 0) {
        const unsigned qg = (unsigned) std::min<int64_t>((n_vec16 + 255) / 256, (int64_t) sms * 16);
        q4_x16_to_e4m3_kernel<<<qg, 256, 0, sf>>>(
            static_cast<const uint16_t*>(tl_x16),
            const_cast<uint8_t*>(static_cast<const uint8_t*>(xa)), n_vec16);
    }

    const int64_t tiles = (n + 127) / 128 + (b.e1 - b.e0);
    const bool preempt = q4_pf_moe_preempt_active();
    const uint8_t* x_e8 = static_cast<const uint8_t*>(xa);
    uint16_t* h_e8 = static_cast<uint16_t*>(ha);

#define AGX_LAUNCH_E4M3_GU(T) do { \
    int occ = 1; \
    if (!setup_async_e4m3_kernel<T, true, false>(dev, occ)) return decline("setup_gu_launch"); \
    const int64_t work = tiles * (GU_ROWS_N / 128); \
    const unsigned grid = preempt ? (unsigned) work : (unsigned) std::min<int64_t>(work, (int64_t) sms * occ); \
    native_f16a_i8tc_async_kernel<T, true><<<grid, 256, q4_f16a_i8tc_async_smem_bytes(T), sf>>>( \
        b, g, tb, x_e8, src, h_e8, nullptr); \
} while (0)

#define AGX_LAUNCH_E4M3_D(T) do { \
    int occ = 1; \
    const int64_t work = tiles * (D_ROWS_N / 128); \
    if (use_dm16 && setup_async_e4m3_kernel<T, false, true>(dev, occ)) { \
        const unsigned grid = preempt ? (unsigned) work : (unsigned) std::min<int64_t>(work, (int64_t) sms * occ); \
        native_f16a_i8tc_async_dm16_kernel<T><<<grid, 256, q4_f16a_i8tc_async_smem_bytes(T), sf>>>( \
            b, g, tb, reinterpret_cast<const uint8_t*>(h_e8), src, nullptr, dm); \
    } else if (setup_async_e4m3_kernel<T, false, false>(dev, occ)) { \
        const unsigned grid = preempt ? (unsigned) work : (unsigned) std::min<int64_t>(work, (int64_t) sms * occ); \
        native_f16a_i8tc_async_kernel<T, false><<<grid, 256, q4_f16a_i8tc_async_smem_bytes(T), sf>>>( \
            b, g, tb, reinterpret_cast<const uint8_t*>(h_e8), src, nullptr, dm); \
    } else { return decline("setup_d"); } \
} while (0)

    switch (g.gu_type) {
        case T_Q2_K:    AGX_LAUNCH_E4M3_GU(T_Q2_K);    break;
        case T_Q3_K:    AGX_LAUNCH_E4M3_GU(T_Q3_K);    break;
        case T_Q2_0:    AGX_LAUNCH_E4M3_GU(T_Q2_0);    break;
        case T_Q4_K:    AGX_LAUNCH_E4M3_GU(T_Q4_K);    break;
        case T_Q5_K:    AGX_LAUNCH_E4M3_GU(T_Q5_K);    break;
        case T_IQ2_XXS: AGX_LAUNCH_E4M3_GU(T_IQ2_XXS); break;
        case T_IQ2_XS:  AGX_LAUNCH_E4M3_GU(T_IQ2_XS);  break;
        case T_IQ2_S:   AGX_LAUNCH_E4M3_GU(T_IQ2_S);   break;
        case T_IQ3_XXS: AGX_LAUNCH_E4M3_GU(T_IQ3_XXS); break;
        case T_IQ3_S:   AGX_LAUNCH_E4M3_GU(T_IQ3_S);   break;
        case T_IQ1_M:   AGX_LAUNCH_E4M3_GU(T_IQ1_M);   break;
        default: return decline("gu_default");
    }
    if (n > 0) {
        const unsigned qgrid = (unsigned) std::min<int64_t>(n, (int64_t) sms * 16);
        q4_h16_inplace_e4m3_kernel<<<qgrid, 128, 0, sf>>>(
            reinterpret_cast<uint8_t*>(h_e8), tb.off, b.e0, b.e1);
    }
    switch (g.d_type) {
        case T_Q2_K:    AGX_LAUNCH_E4M3_D(T_Q2_K);    break;
        case T_Q3_K:    AGX_LAUNCH_E4M3_D(T_Q3_K);    break;
        case T_Q2_0:    AGX_LAUNCH_E4M3_D(T_Q2_0);    break;
        case T_Q4_K:    AGX_LAUNCH_E4M3_D(T_Q4_K);    break;
        case T_Q5_K:    AGX_LAUNCH_E4M3_D(T_Q5_K);    break;
        case T_IQ2_XXS: AGX_LAUNCH_E4M3_D(T_IQ2_XXS); break;
        case T_IQ2_XS:  AGX_LAUNCH_E4M3_D(T_IQ2_XS);  break;
        case T_IQ2_S:   AGX_LAUNCH_E4M3_D(T_IQ2_S);   break;
        case T_IQ3_XXS: AGX_LAUNCH_E4M3_D(T_IQ3_XXS); break;
        case T_IQ3_S:   AGX_LAUNCH_E4M3_D(T_IQ3_S);   break;
        case T_IQ1_M:   AGX_LAUNCH_E4M3_D(T_IQ1_M);   break;
        default: return decline("d_default");
    }
#undef AGX_LAUNCH_E4M3_GU
#undef AGX_LAUNCH_E4M3_D

    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "strata-agx: dm16 cuda_err=%s gu=%d d=%d\n",
                     cudaGetErrorString(err), g.gu_type, g.d_type);
        std::fflush(stderr);
        return decline("cuda_err");
    }
    if (dm16_used_out) *dm16_used_out = use_dm16;
    return true;
}

// ---- Unified Lane A MoE dispatchers called by upstream moe_fused_iq.cu hooks ----
bool moe_native_supported(int gu_type, int d_type) noexcept {
    return moe_e4m3_async_supported(gu_type, d_type) || moe_i8tc_supported(gu_type, d_type);
}

bool moe_native_wide() noexcept {
    return moe_e4m3_async_wide_ready() || moe_i8tc_wide_ready();
}

bool moe_kscalar_prefill_t_ok(int gu_type, int d_type, int64_t n_tok) noexcept {
    if (!moe_native_supported(gu_type, d_type)) return true;
    if (!is_agx_only_pair(gu_type, d_type)) return true;
    return n_tok >= std::max<int64_t>(256, flags().moe_kscalar_min_t);
}

bool moe_f16a_will_use_async(int gu_type, int d_type, int64_t n_rows, size_t h_bytes,
                             const void* x16, const void* xa) noexcept {
    if (!moe_native_supported(gu_type, d_type)) return false;
    if (!x16 || !xa || xa == x16) return false;
    if (((reinterpret_cast<uintptr_t>(x16) | reinterpret_cast<uintptr_t>(xa)) & 15u) != 0u) return false;
    const int64_t k_used = strata::core::kCompiledGeometry.n_expert_used;
    if (n_rows < std::max<int64_t>(256, flags().moe_kscalar_min_t) * k_used) return false;
    return h_bytes >= (size_t) n_rows * (size_t) D_ROWS_K * 2u;
}

size_t moe_extra_h_f16_floats(size_t T, int64_t K, int64_t kFF) noexcept {
    if constexpr (!kKqDownGeo) return 0;
    const auto& fl = flags();
    if (!fl.moe_async_pipe && !fl.moe_kscalar_fp8 && !fl.moe_iq1m_fused) return 0;
    int dev = -1;
    const int cc = agx_query_cc(dev);
    if (cc > 0 && !e4m3_moe_allowed_on_cc(cc)) return 0;
    return (T * (size_t) K * (size_t) kFF * sizeof(uint16_t) + 3u) / 4u;
}

bool try_experts_native_batch(const strata::prefill::fused::Batch& b,
                              const NativeGeom& g, int n_expert, int64_t n,
                              const void* scratch, const void* xa,
                              const int32_t* src, void* ha, float* dm, void* stream,
                              bool want_dm16, bool* dm16_used_out) {
    if (dm16_used_out) *dm16_used_out = false;
    if constexpr (!kKqDownGeo) return false;
    const int32_t cnt = b.e1 - b.e0;
    if (cnt <= 0 || cnt > strata::prefill::fused::kMaxBatch) return false;
    WideBatch w{};
    w.e0 = b.e0;
    w.e1 = b.e1;
    for (int32_t j = 0; j < cnt; ++j) w.blob[j] = b.blob[j];
    return try_experts_native_wide(w, g, n_expert, n, scratch, xa, src, ha, dm, stream,
                                   want_dm16, dm16_used_out);
}

bool try_experts_native_wide(const WideBatch& b, const NativeGeom& g,
                             int n_expert, int64_t n, const void* scratch, const void* xa,
                             const int32_t* src, void* ha, float* dm, void* stream,
                             bool want_dm16, bool* dm16_used_out) {
    if (dm16_used_out) *dm16_used_out = false;
    // Priority: exact unified sm_80+ INT8 TC (IQ3_I8TC-v4 / KSCALAR_I8TC TR128) -> sm_89+ E4M3_ASYNC DM16.
    if (try_moe_i8tc_wide(b, g, n_expert, n, scratch, xa, src, ha, dm, stream)) {
        return true;
    }
    return try_moe_e4m3_async_dm16_wide(b, g, n_expert, n, scratch, xa, src, ha, dm, stream,
                                        want_dm16, dm16_used_out);
}

}  // namespace strata::agx::prefill

#endif  // STRATA_AGX_EXT && !HIP
